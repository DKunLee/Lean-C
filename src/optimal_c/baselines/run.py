"""Frozen M4 inputs, resumable generation and common held-out scoring."""

import json
import platform
import re
import subprocess
from collections import Counter
from copy import deepcopy
from importlib import metadata
from itertools import islice
from pathlib import Path

import yaml

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import CompilerConfig, evaluate_rewrite
from optimal_c.evaluator.core import _verdict_from_sizes
from optimal_c.teacher.extract import extract_and_normalize_c_code
from optimal_c.teacher.readability import assess_c_readability
from optimal_c.training import SFTConfig
from optimal_c.training.data import read_jsonl

from . import openrouter
from .generate import candidates
from .preflight import infrastructure, verified
from .storage import (
    Incompatible,
    Journal,
    atomic,
    digest,
    encoded,
    fingerprint,
    freeze_json,
    ordered_jobs,
    read_json,
    retry_io,
    writer,
)


def load_test_records(splits: dict) -> list[PreparedRecord]:
    records = {}
    for dataset, path in splits.items():
        rows = retry_io(lambda path=path: read_jsonl(Path(path)))
        if not rows:
            raise ValueError(f"Empty split: {path}")
        for row in rows:
            record = PreparedRecord.from_dict(row)
            pid = record.program_id
            labels = ("test", "test_real") if dataset == "exebench" else ("test",)
            parts = pid.split(":")
            if (
                record.split not in labels
                or record.dataset != dataset
                or (
                    parts[0] in ("codenet", "exebench")
                    and len(parts) > 1
                    and (parts[0] != dataset or parts[1] not in labels)
                )
            ):
                raise ValueError(f"Expected {dataset} test record, got {pid} ({record.split})")
            if not pid.strip() or pid in records:
                raise ValueError(f"Empty or duplicate program_id: {pid}")
            records[pid] = record
    return sorted(records.values(), key=lambda r: r.program_id)


def systems_for(config):
    base = config["baselines"]
    systems = {}
    if base["identity_original"]:
        systems["original"] = ("original", {})
    if base["c_linter"]:
        systems["clang-tidy"] = ("lint", base["c_linter"])
    for name, model in config["models"].items():
        systems[f"{name}_nft"] = ("nft", model)
        systems[f"{name}_ft"] = ("ft", model)
    for name, settings in base["commercial_llms"].items():
        if name in systems or not settings.get("model"):
            raise ValueError(f"Invalid comparator: {name}")
        if settings.get("provider") == "openrouter" and settings != {
            "provider": "openrouter",
            "model": openrouter.MODEL,
        }:
            raise ValueError("Expected the pinned M4 OpenRouter configuration")
        systems[name] = ("teacher", settings)
    return systems


def run_dir(options):
    return Path(options["results_dir"]) / "runs" / options["run_id"]


def load_config(path, *, system=None):
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    opts = config["evaluation"]
    systems = systems_for(config)
    if system is not None and system not in systems:
        raise ValueError(f"Unknown system {system}. Choose from {list(systems)}")
    for settings in [opts, *config["models"].values()]:
        size = settings.get("batch_size", 1)
        if type(size) is not int or size < 1:
            raise ValueError("batch_size must be a positive integer")
    if not systems or any(
        not re.fullmatch(r"[\w-][\w.-]*", name) for name in [opts["run_id"], *systems]
    ):
        raise ValueError("Provide valid system names and run_id")
    if (
        type(opts["k"]) is not int
        or opts["k"] < 1
        or opts["workers"] < 1
        or opts["max_new_tokens"] < 1
        or opts["audit_size"] < 0
        or not 0 < opts["top_p"] <= 1
        or (opts["k"] > 1 and opts["temperature"] <= 0)
    ):
        raise ValueError("Invalid evaluation settings")
    kinds = [kind for kind, _ in systems.values()]
    if (
        set(opts["test_splits"]) != {"exebench", "codenet"}
        or (system is None and not {"original", "lint", "teacher"} <= set(kinds))
        or kinds.count("ft") != 2
        or any(
            v["provider"].strip().lower() == "mock" for k, v in systems.values() if k == "teacher"
        )
    ):
        raise ValueError(
            "Full M4 requires both splits, both models, identity, linter "
            "and a configured commercial_llms comparator"
        )
    return config


def tool_versions(config, compiler, *, lint=True):
    opts = config["evaluation"]
    pinned = yaml.safe_load(Path(opts["compiler_config"]).read_text())["compiler"]["version"]
    versions = {}
    tools = [compiler.binary, compiler.cxx_binary]
    if lint:
        tools.append(config["baselines"]["c_linter"]["tool"])
    for tool in tools:
        version = subprocess.check_output([tool, "--version"], text=True).strip()
        if tool in (compiler.binary, compiler.cxx_binary) and not re.search(
            rf"version {re.escape(pinned)}\b", version
        ):
            raise RuntimeError(f"Expected {tool} {pinned}, got {version}")
        versions[tool] = version
    return versions


def environment():
    packages = {}
    for name in (
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "huggingface-hub",
        "tokenizers",
        "bitsandbytes",
        "pyyaml",
        "matplotlib",
        "vllm",
    ):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    return {
        "git_commit": git.stdout.strip() or None,
        "python": platform.python_version(),
        "packages": packages,
    }


def protocol(config, system=None):
    """Ignore machine-specific storage roots, retaining input identities."""
    result = deepcopy(config)
    if system and system not in config["baselines"]["commercial_llms"]:
        # Local generation can precede provider selection. Final reporting still
        # enumerates and validates every comparator from the full configuration.
        result["baselines"]["commercial_llms"] = {}
    opts = result["evaluation"]
    opts.pop("results_dir")
    opts["test_splits"] = {ds: Path(p).name for ds, p in opts["test_splits"].items()}
    opts["compiler_config"] = Path(opts["compiler_config"]).name
    for settings in result["models"].values():
        settings["config"] = Path(settings["config"]).name
        settings["adapter"] = "/".join(Path(settings["adapter"]).parts[-2:])
    return result


def freeze(config, records, compiler, folder, validation, *, create, system=None):
    opts = config["evaluation"]
    files = {
        "compiler": Path(opts["compiler_config"]),
    }
    models = set()
    for tag, settings in config["models"].items():
        path = Path(settings["config"])
        files[f"{tag}_config"] = path
        name = SFTConfig.from_yaml(path).model.base_model_name
        if name in models:
            raise ValueError(f"Duplicate base model: {name}")
        models.add(name)
        if system and (system != f"{tag}_ft" or not create):
            continue
        adapter = Path(settings["adapter"])
        meta = adapter / "adapter_config.json"
        if json.loads(meta.read_text())["base_model_name_or_path"] != name:
            raise ValueError(f"Adapter does not match {name}: {adapter}")
        weights = adapter / "adapter_model.safetensors"
        files[f"{tag}_meta"] = meta
        files[f"{tag}_weights"] = weights if weights.exists() else adapter / "adapter_model.bin"
    manifest = {
        "config": config,
        "system": system,
        "environment": environment(),
        "tools": tool_versions(config, compiler) if not system else {},
        "sha256": {
            **{key: digest(p) for key, p in files.items()},
            **{ds: validation["sha256"][f"{ds}_test.jsonl"] for ds in opts["test_splits"]},
        },
        "validation": fingerprint(validation),
        "counts": dict(Counter(r.dataset for r in records)),
        "programs": {r.program_id: r.dataset for r in records},
    }
    path = folder / "manifest.json"
    for tag in config["models"]:
        pin = run_dir(opts) / f"{tag}.adapter.json"
        if (
            pin.exists()
            and f"{tag}_meta" in manifest["sha256"]
            and any(
                manifest["sha256"][f"{tag}_{key}"] != expected
                for key, expected in read_json(pin).items()
            )
        ):
            raise Incompatible(f"Adapter changed after configuration: {tag}")
    if not create and not path.exists():
        raise ValueError("Missing run manifest. Finish script 05 first.")
    if system and not create:
        saved = read_json(path)
        if (
            saved["system"] != system
            or saved["validation"] != manifest["validation"]
            or protocol(saved["config"], system) != protocol(config, system)
            or saved["programs"] != manifest["programs"]
            or any(saved["sha256"].get(k) != v for k, v in manifest["sha256"].items())
            or saved["environment"]["git_commit"] != manifest["environment"]["git_commit"]
        ):
            raise Incompatible("Generation inputs changed before scoring")
        score_info = {
            "environment": manifest["environment"],
            "tools": tool_versions(config, compiler, lint=False),
        }
        score_path = folder / "scoring.json"
        freeze_json(score_path, score_info)
        return
    if system == "clang-tidy":
        tool = config["baselines"]["c_linter"]["tool"]
        manifest["tools"][tool] = subprocess.check_output([tool, "--version"], text=True).strip()
    if not path.exists() and any(
        p
        for p in folder.iterdir()
        if p.name not in {"validated", "experiment.json", "logs", "probe"}
        and not p.name.startswith(".")
    ):
        raise Incompatible(f"Untracked run files in {folder}")
    freeze_json(path, manifest)


def count_for(kind, options):
    return 1 if kind in ("original", "lint") else options["k"]


def generate(config, records, compiler, folder, *, fine_tuned, selected=None):
    opts = config["evaluation"]
    outputs = {}
    systems = systems_for(config)
    for system in sorted(systems, key=lambda name: systems[name][0] == "ft"):
        if selected and selected != system:
            continue
        kind, settings = systems[system]
        path = folder / f"generated_{system}.jsonl"
        if selected and fine_tuned and not path.with_suffix(".sha256").exists():
            raise ValueError(f"Incomplete {system}. Finish script 05 first.")
        seal = path.with_suffix(".sha256")
        if seal.exists() and (not path.exists() or seal.read_text() != digest(path)):
            raise Incompatible(f"Changed generation cache: {path}")
        journal = Journal(path, digest(folder / "manifest.json"))
        rows = journal.rows
        n = count_for(kind, opts)
        for index, row in enumerate(rows):
            if (
                index >= len(records)
                or row["program_id"] != records[index].program_id
                or row["system"] != system
                or not isinstance(row["texts"], list)
                or len(row["texts"]) != n
                or not all(isinstance(t, str) for t in row["texts"])
            ):
                raise ValueError(f"Invalid generation cache: {path}")
        if len(rows) < len(records):
            if not selected and kind == "ft" and not fine_tuned:
                continue
            if (selected or kind != "ft") and fine_tuned:
                raise ValueError(f"Incomplete {system}. Finish script 05 first.")
            if path.with_suffix(".sha256").exists():
                raise ValueError(f"Truncated completed generation cache: {path}")
            size = (
                settings.get("batch_size", opts.get("batch_size", 1))
                if kind in ("ft", "nft")
                else 1
            )
            # Replay the original batch after interruption so sampling uses the same seed and padding.
            skip = len(rows) % size
            start = len(rows) - skip
            pending = list(enumerate(records[start:], start=start))
            print(f"{system}: {len(rows)}/{len(records)} complete", flush=True)
            if kind == "teacher" and settings["provider"] == "openrouter":
                binding = digest(folder / "manifest.json")
                openrouter.probe(folder / "probe", fingerprint(protocol(config)))
                stream = openrouter.generate(folder, binding, records, opts, len(rows))
                for saved in rows:
                    if next(stream) != saved["texts"]:
                        raise Incompatible("Saved requests differ from generation")
            else:
                stream = candidates(
                    kind, settings, opts, compiler, pending, path.with_suffix(".revision.json")
                )
            for (_, rec), texts in zip(pending[skip:], islice(stream, skip, None), strict=True):
                if len(texts) != n or not all(isinstance(t, str) for t in texts):
                    raise ValueError(f"Incomplete backend response for {rec.program_id}")
                row = {"program_id": rec.program_id, "system": system, "texts": texts}
                journal.append(row)
                if len(rows) % 10 == 0 or len(rows) == len(records):
                    print(f"{system}: {len(rows)}/{len(records)} complete", flush=True)
        outputs[system] = rows
        # Seal completed outputs so a partial resume cannot mix changed candidates
        # with previously scored rows.
        checksum = digest(path)
        if seal.exists():
            if seal.read_text() != checksum:
                raise ValueError(f"Changed generation cache: {path}")
        else:
            atomic(seal, checksum.encode())
    return outputs


def score_program(record, index, outputs, systems, opts, compiler, baseline):
    spec = record.to_program_spec()
    if (baseline.o0.text_bytes, baseline.oz.text_bytes) != (
        record.o0_text_bytes,
        record.oz_text_bytes,
    ):
        raise RuntimeError(f"Original sizes differ from M1 for {record.program_id}")
    rows = []
    for system, generations in outputs.items():
        kind, _ = systems[system]
        for rank, raw in enumerate(generations[index]["texts"], 1):
            code = raw if kind in ("original", "lint") else extract_and_normalize_c_code(raw)
            if kind == "original" and code == spec.source_code:
                result = _verdict_from_sizes(spec, baseline, baseline.o0, baseline.oz)
            else:
                # A malformed model string (e.g. an unpaired JSON surrogate) is
                # invalid source. Never turn evaluator exceptions into false negatives.
                try:
                    code.encode("utf-8")
                except UnicodeEncodeError:
                    code = ""
                result = evaluate_rewrite(spec, code, compiler, baseline=baseline)
                if result.failure_reason and result.failure_reason.value != "test_output_mismatch":
                    infrastructure(result.failure_detail)
            readability = assess_c_readability(record.source_code, code, **opts["readability"])
            rows.append(
                dict(
                    result.to_dict(),
                    system=system,
                    rank=rank,
                    split=record.split,
                    original_code=record.source_code,
                    candidate_code=code,
                    raw_completion=raw,
                    readability=readability.to_dict(),
                )
            )
    return rows


def run(path, *, evaluate=False, system=None):
    config = load_config(path, system=system)
    opts = config["evaluation"]
    compiler = CompilerConfig.from_yaml(Path(opts["compiler_config"]))
    folder = run_dir(opts)
    if system:
        folder = folder / "systems" / system
    records, cache, validation = verified(config, compiler if evaluate else None)
    with writer(folder, "system"):
        freeze(config, records, compiler, folder, validation, create=not evaluate, system=system)
        execute(config, records, cache, compiler, folder, evaluate, system)


def execute(config, records, cache, compiler, folder, evaluate, system):
    opts = config["evaluation"]
    outputs = generate(config, records, compiler, folder, fine_tuned=evaluate, selected=system)
    if not evaluate:
        return

    systems = systems_for(config)
    binding = {
        p.name: digest(p)
        for p in folder.iterdir()
        if p.name in ("manifest.json", "scoring.json")
        or p.name.endswith((".sha256", ".revision.json"))
    }
    journal = Journal(folder / "scored.jsonl", binding)
    done = journal.rows
    for i, group in enumerate(done):
        if i >= len(records) or group["program_id"] != records[i].program_id:
            raise Incompatible("Invalid score journal")
        expected = [
            (name, rank, text, records[i].program_id, records[i].dataset)
            for name, gens in outputs.items()
            for rank, text in enumerate(gens[i]["texts"], 1)
        ]
        if expected != [
            (r["system"], r["rank"], r["raw_completion"], r["program_id"], r["dataset"])
            for r in group["rows"]
        ]:
            raise Incompatible("Score journal does not match generation")

    def score(i):
        return score_program(
            records[i], i, outputs, systems, opts, compiler, cache[records[i].program_id]
        )

    for rows in ordered_jobs(score, range(len(done), len(records)), opts["workers"]):
        group = {"program_id": rows[0]["program_id"], "rows": rows}
        journal.append(group)
        if len(done) % 10 == 0 or len(done) == len(records):
            print(f"Scored {len(done)}/{len(records)} programs", flush=True)
    for filename, success in [("data_succeed.jsonl", True), ("data_failed.jsonl", False)]:
        payload = b"".join(
            encoded(row) + b"\n"
            for group in done
            for row in group["rows"]
            if row["succeeded"] is success
        )
        if not (folder / "complete.json").exists():
            atomic(folder / filename, payload)
    freeze_json(folder / "complete.json", completion(folder, outputs))


def completion(folder, systems):
    names = ["manifest.json", "scored.jsonl", "data_succeed.jsonl", "data_failed.jsonl"]
    if (folder / "scoring.json").exists():
        names.append("scoring.json")
    if (folder / "requests.jsonl").exists():
        names.extend(["requests.jsonl", "pricing.json", "probe/requests.jsonl", "probe/probe.json"])
    for system in systems:
        stem = f"generated_{system}"
        names.extend([stem + ".jsonl", stem + ".sha256"])
        if (folder / (stem + ".revision.json")).exists():
            names.append(stem + ".revision.json")
    return {name: digest(folder / name) for name in names}

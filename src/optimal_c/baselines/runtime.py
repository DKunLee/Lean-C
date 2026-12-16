"""Real Colab checks and isolated M4 stage entrypoints. No fixture substitution."""

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import yaml

from optimal_c.evaluator import CompilerConfig
from optimal_c.teacher.extract import extract_and_normalize_c_code
from optimal_c.training import SFTConfig, val_eval

from . import openrouter, preflight, run
from .generate import candidates
from .storage import (
    Incompatible,
    SharedFailure,
    atomic,
    digest,
    fingerprint,
    freeze_json,
    read_json,
    save,
    transient,
    writer,
)


def validation_samples(path, ds):
    if "test" in path.name.lower():
        raise SharedFailure("Smoke inference requires validation files")
    rows = val_eval.load_val_records([path])
    if not rows or any(
        r.dataset != ds or r.split not in {"val", "valid", "valid_real", "validation"} for r in rows
    ):
        raise SharedFailure(f"Bad validation split {path}")
    return rows


def configure(root, run_id, batch_size, workers):
    import torch

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0):
        raise SharedFailure("Select a Colab T4 GPU and resume")
    config = yaml.safe_load(Path("configs/eval.yaml").read_text())
    opts = config["evaluation"]
    opts.update(
        run_id=run_id, results_dir=str(root / "results"), batch_size=batch_size, workers=workers
    )
    opts["test_splits"] = {k: str(root / v) for k, v in opts["test_splits"].items()}
    config["baselines"]["commercial_llms"] = {
        "comparator": {"provider": "openrouter", "model": openrouter.MODEL}
    }
    folder = run.run_dir(opts)
    compiler = CompilerConfig.from_yaml(Path(opts["compiler_config"]))
    tools = run.tool_versions(config, compiler)
    print(torch.cuda.get_device_name(0), tools, flush=True)
    # Test the actual mounted directory with a write, sync, rename and readback.
    token = os.urandom(32)
    atomic(folder / "drive.probe", token)
    if (folder / "drive.probe").read_bytes() != token:
        raise SharedFailure("Drive readback mismatch")
    unavailable = {}
    for tag, settings in config["models"].items():
        adapter = root / settings["adapter"]
        settings["adapter"] = str(adapter)
        info = adapter / "adapter_config.json"
        model = SFTConfig.from_yaml(Path(settings["config"])).model.base_model_name
        weights = adapter / "adapter_model.safetensors"
        if not weights.is_file():
            weights = adapter / "adapter_model.bin"
        if not info.is_file() or not weights.is_file() or not weights.stat().st_size:
            unavailable[f"{tag}_ft"] = f"Missing adapter files at {adapter}"
            continue
        meta = read_json(info)
        if meta["base_model_name_or_path"] != model or meta.get("peft_type") != "LORA":
            unavailable[f"{tag}_ft"] = f"{adapter} is not the expected LoRA for {model}"
            continue
        revision = meta.get("revision")
        if revision and re.fullmatch("[a-f0-9]{40}", revision):
            settings["revision"] = revision
        freeze_json(
            folder / f"{tag}.adapter.json",
            {
                "meta": digest(info),
                "weights": digest(weights),
                "config": digest(Path(settings["config"])),
            },
        )
    save(folder / "unavailable.json", unavailable)
    for name, detail in unavailable.items():
        print(f"{name} unavailable: {detail}", flush=True)
    val = {ds: root / "data" / "processed" / f"{ds}_val.jsonl" for ds in opts["test_splits"]}
    env = run.environment()
    if env["git_commit"] != read_json(folder / "checkout.json")["commit"]:
        raise Incompatible("Git checkout differs from the saved revision")
    frozen = {
        "config": config,
        "environment": env,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "tools": tools,
        "validation": {ds: digest(path) for ds, path in val.items()},
        "original": {ds: digest(Path(path)) for ds, path in opts["test_splits"].items()},
    }
    freeze_json(folder / "experiment.json", frozen)
    freeze_json(folder / "config.json", config)
    run.load_config(folder / "config.json")
    selected = {}
    previous = (
        read_json(folder / "validation_samples.json")
        if (folder / "validation_samples.json").exists()
        else {}
    )
    for ds, path in val.items():
        for rec in validation_samples(path, ds)[:10]:
            if previous and rec.program_id != previous[ds]:
                continue
            check = preflight.check_original(rec, compiler, True)
            if not check["failure"] and not (check["diagnostic"] or {}).get("inconclusive"):
                selected[ds] = rec.program_id
                print(f"Real {ds} validation harness passed for {rec.program_id}")
                break
            print(f"Validation harness rejected {rec.program_id}: {check['detail'][:400]}")
        if ds not in selected:
            raise SharedFailure(f"No valid {ds} runtime sample in first ten validation records")
    freeze_json(folder / "validation_samples.json", selected)


def benchmark(config, system, root):
    import torch

    opts = config["evaluation"]
    folder = run.run_dir(opts)
    destination = folder / "validation" / system
    destination.mkdir(parents=True, exist_ok=True)
    kind, settings = run.systems_for(config)[system]
    samples = []
    for ds, pid in read_json(folder / "validation_samples.json").items():
        path = root / "data" / "processed" / f"{ds}_val.jsonl"
        samples.append(next(r for r in validation_samples(path, ds) if r.program_id == pid))
    size = settings.get("batch_size", opts["batch_size"])
    while len(samples) < size:
        samples.extend(samples[: size - len(samples)])
    revision = destination / "model.json"
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    outputs = list(candidates(kind, settings, opts, None, list(enumerate(samples)), revision))
    torch.cuda.synchronize()
    seconds = time.monotonic() - start
    if len(outputs) != len(samples) or any(len(x) != opts["k"] for x in outputs):
        raise RuntimeError("Incomplete validation generation")
    if not any(extract_and_normalize_c_code(text) for group in outputs for text in group):
        raise RuntimeError("No C extracted from validation smoke test")
    stats = {
        "samples": [r.program_id for r in samples],
        "batch_size": size,
        "seconds_including_load": seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "generations": sum(map(len, outputs)),
        "revision": read_json(revision),
        "experiment": digest(folder / "experiment.json"),
    }
    print(json.dumps(stats, indent=2), flush=True)
    save(destination / "passed.json", stats)


def stage(args):
    root = Path(args.root)
    folder = root / "results" / "runs" / args.run_id
    if args.stage == "configure":
        configure(root, args.run_id, args.batch_size, args.workers)
        return
    path = folder / "config.json"
    config = run.load_config(path)
    if read_json(folder / "experiment.json")["config"] != config:
        raise Incompatible("Frozen experiment configuration changed")
    if args.stage == "preflight":
        preflight.prepare(config)
    elif args.stage == "benchmark":
        benchmark(config, args.system, root)
    elif args.stage == "probe":
        target = folder / "systems" / "comparator"
        with writer(target, "system"):
            openrouter.probe(target / "probe", fingerprint(run.protocol(config)))
    elif args.stage == "report":
        from optimal_c.analysis.report import analyze

        analyze(path, combine=True)
    else:
        run.run(path, evaluate=args.stage == "score", system=args.system)


def temporary_download(exc):
    seen = set()
    while exc and id(exc) not in seen:
        seen.add(id(exc))
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code:
            return code in (429, 500, 502, 503, 504)
        if isinstance(exc, (ConnectionError, TimeoutError)) or type(exc).__name__ in {
            "ConnectTimeout",
            "ReadTimeout",
            "ConnectError",
            "RemoteProtocolError",
        }:
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["configure", "preflight", "benchmark", "probe", "generate", "score", "report"],
    )
    parser.add_argument("--root", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--system")
    args = parser.parse_args()
    try:
        stage(args)
    except Exception as exc:  # noqa: BLE001 - process boundary, preserve full traceback and status
        traceback.print_exc()
        if isinstance(exc, SharedFailure):
            return 70
        if transient(exc):
            return 75
        if (
            args.stage in ("benchmark", "generate")
            and args.system
            and args.system.startswith("qwen")
            and temporary_download(exc)
        ):
            return 76
        if (
            isinstance(exc, OSError)
            and exc.errno is not None
            and args.stage not in ("probe", "benchmark")
        ):
            return 70
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Rebuild M4 aggregates from a complete, paired set of scored candidates."""

import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from optimal_c.baselines.openrouter import usage_summary
from optimal_c.baselines.preflight import verified
from optimal_c.baselines.run import (
    completion,
    count_for,
    environment,
    load_config,
    protocol,
    run_dir,
    systems_for,
)
from optimal_c.baselines.storage import Incompatible, digest, fingerprint, read_json, save, writer
from optimal_c.evaluator import FailureReason
from optimal_c.training import SFTConfig
from optimal_c.training.data import read_jsonl
from optimal_c.training.val_eval import summarize_scores


def checked_rows(config, *, combine=False):
    opts = config["evaluation"]
    folder = run_dir(opts)
    systems = systems_for(config)
    records, cache, validation = verified(config)
    membership = {r.program_id: r.dataset for r in records}
    if combine:
        extra = {p.name for p in (folder / "systems").iterdir() if p.is_dir()} - systems.keys()
        if extra:
            raise Incompatible(f"Unexpected system directories: {extra}")
    commit = environment()["git_commit"]
    if commit != validation["inputs"]["commit"] or not commit:
        raise Incompatible("Different or missing evaluator commit")
    sources = {}
    common = None
    revisions = {}
    for name in systems if combine else [None]:
        source = folder / "systems" / name if name else folder
        manifest = json.loads((source / "manifest.json").read_text())
        if manifest.get("system") != name or protocol(manifest["config"], name) != protocol(
            config, name
        ):
            raise ValueError(f"Configuration differs from the run manifest for {name}")
        programs = manifest["programs"]
        hashes = manifest["sha256"]
        if (
            manifest["validation"] != fingerprint(validation)
            or programs != membership
            or manifest["environment"]["git_commit"] != commit
            or hashes["compiler"] != digest(Path(opts["compiler_config"]))
            or hashes["compiler"] != validation["inputs"]["compiler"]
            or any(
                hashes[ds] != validation["sha256"][f"{ds}_test.jsonl"] for ds in opts["test_splits"]
            )
        ):
            raise Incompatible(f"Incompatible preflight or compiler for {name}")
        if (
            set(programs.values()) != set(opts["test_splits"])
            or dict(Counter(programs.values())) != manifest["counts"]
        ):
            raise ValueError("Invalid dataset counts")
        if combine:
            scoring = json.loads((source / "scoring.json").read_text())
            if scoring["environment"]["git_commit"] != manifest["environment"]["git_commit"]:
                raise ValueError(f"Scoring commit differs from generation for {name}")
            if scoring["tools"] != validation["inputs"]["tools"]:
                raise Incompatible(f"Changed scoring compiler for {name}")
            shared = (
                programs,
                {
                    key: hashes[key]
                    for key in [
                        "compiler",
                        *opts["test_splits"],
                        *(f"{tag}_config" for tag in config["models"]),
                    ]
                },
                manifest["environment"]["git_commit"],
                scoring["tools"],
            )
            if common is not None and shared != common:
                raise ValueError(f"Incompatible distributed inputs for {name}")
            common = shared
        sources[name] = source
        for tag in config["models"]:
            for suffix in ("ft", "nft"):
                local = f"{tag}_{suffix}"
                if name and local != name:
                    continue
                revision = json.loads((source / f"generated_{local}.revision.json").read_text())
                settings = config["models"][tag]
                model_path = Path(settings["config"])
                pin = settings.get("revision")
                if (
                    hashes[f"{tag}_config"] != digest(model_path)
                    or revision["model"] != SFTConfig.from_yaml(model_path).model.base_model_name
                    or revision["requested"] != pin
                    or (
                        pin
                        and len(pin) == 40
                        and (
                            revision["resolved"] not in (pin, None)
                            or revision["tokenizer"] not in (pin, None)
                        )
                    )
                ):
                    raise Incompatible(f"Incorrect model identity: {local}")
                if suffix == "ft":
                    pin_path = folder / f"{tag}.adapter.json"
                    if pin_path.exists() and any(
                        hashes[f"{tag}_{key}"] != expected
                        for key, expected in read_json(pin_path).items()
                    ):
                        raise Incompatible(f"Adapter differs from frozen run: {tag}")
                    adapter = Path(settings["adapter"])
                    weights = adapter / "adapter_model.safetensors"
                    if not weights.exists():
                        weights = adapter / "adapter_model.bin"
                    if hashes[f"{tag}_meta"] != digest(adapter / "adapter_config.json") or hashes[
                        f"{tag}_weights"
                    ] != digest(weights):
                        raise Incompatible(f"Adapter changed for {local}")
                if revisions.setdefault(tag, revision) != revision:
                    raise ValueError(f"Different model revisions for {tag}")
    expected = {
        (system, pid, rank)
        for system, (kind, _) in systems.items()
        for pid in programs
        for rank in range(1, count_for(kind, opts) + 1)
    }
    rows = []
    for name, source in sources.items():
        for filename, success in [("data_succeed", True), ("data_failed", False)]:
            rows.extend(
                read_outcomes(source / f"{filename}.jsonl", success, name, programs, expected)
            )
    if expected or not rows:
        raise ValueError(f"Incomplete evaluation: missing {len(expected)} results")
    for row in rows:
        base = cache[row["program_id"]]
        if (row["orig_o0_text"], row["orig_oz_text"], row["orig_gap"]) != (
            base.o0.text_bytes,
            base.oz.text_bytes,
            base.gap_bytes,
        ):
            raise Incompatible(f"Original measurement drift: {row['program_id']}")
    for name, source in sources.items():
        if read_json(source / "complete.json") != completion(source, [name] if name else systems):
            raise Incompatible(f"Changed completed artifacts for {name}")
    return sorted(rows, key=lambda r: (r["system"], r["program_id"], r["rank"]))


def read_outcomes(path, success, name, programs, expected):
    for row in read_jsonl(path):
        key = row["system"], row["program_id"], row["rank"]
        if (
            (name and name != row["system"])
            or key not in expected
            or type(row["rank"]) is not int
            or programs[key[1]] != row["dataset"]
            or row["succeeded"] is not success
            or (row["failure_reason"] is None) != success
        ):
            raise ValueError(f"Unexpected or duplicate result: {key}")
        if not success:
            FailureReason(row["failure_reason"])
        expected.remove(key)
        yield row


def aggregate(rows, k):
    groups = defaultdict(list)
    for row in rows:
        for ds in ("all", row["dataset"]):
            groups[row["system"], ds].append(row)
    metrics, taxonomy, readability = [], [], []
    for (system, dataset), group in sorted(groups.items()):
        first = [r for r in group if r["rank"] == 1]
        info = {"system": system, "dataset": dataset}
        summary = summarize_scores(first)["overall"]
        summary.pop("failure_taxonomy")
        hits = {r["program_id"] for r in group if r["succeeded"]}
        metrics.append(
            dict(
                info,
                **summary,
                k=k,
                success_at_k=len(hits) / len(first),
                mean_orig_o0=mean(r["orig_o0_text"] for r in first),
                mean_orig_oz=mean(r["orig_oz_text"] for r in first),
                mean_orig_gap=mean(r["orig_gap"] for r in first),
            )
        )
        for scope, subset in [("first", first), ("all_candidates", group)]:
            counts = Counter(r["failure_reason"] for r in subset)
            for reason in FailureReason:
                count = counts[reason.value]
                taxonomy.append(
                    dict(
                        info,
                        scope=scope,
                        reason=reason.value,
                        count=count,
                        n=len(subset),
                        rate=count / len(subset),
                    )
                )
        scores = [r["readability"] for r in first]
        averages = {
            key: mean(s[key] for s in scores)
            for key in scores[0]
            if key.startswith(("orig_", "cand_"))
        }
        readability.append(
            dict(
                info,
                n=len(first),
                pass_rate=mean(s["passed_readability_gate"] for s in scores),
                **averages,
            )
        )
    return metrics, taxonomy, readability


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(folder, metrics, taxonomy):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    overall = [r for r in metrics if r["dataset"] == "all"]
    names = [r["system"] for r in overall]
    fig, ax = plt.subplots(figsize=(9, max(3, len(names) * 0.65)))
    for key, label, offset in [
        ("success_at_1", "Success@1", -0.18),
        ("success_at_k", f"Success@{overall[0]['k']}", 0.18),
    ]:
        ax.barh(
            [i + offset for i in range(len(names))],
            [r[key] for r in overall],
            height=0.34,
            label=label,
        )
    ax.set_yticks(range(len(names)), names)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("Held-out programs · both datasets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "success.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 6))
    left = [0.0] * len(names)
    for i, reason in enumerate(FailureReason):
        rates = [
            r["rate"]
            for r in taxonomy
            if r["scope"] == "first" and r["dataset"] == "all" and r["reason"] == reason.value
        ]
        ax.barh(names, rates, left=left, label=reason.value, color=plt.get_cmap("tab20")(i))
        left = [a + b for a, b in zip(left, rates, strict=True)]
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title("First-candidate failures as a share of all programs")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(folder / "failures.png", dpi=160)
    plt.close(fig)


def analyze(path, *, combine=False):
    config = load_config(path)
    with writer(run_dir(config["evaluation"]), "report"):
        publish(config, combine)


def publish(config, combine):
    opts = config["evaluation"]
    rows = checked_rows(config, combine=combine)
    root = Path(opts["results_dir"])
    folder = run_dir(opts)
    tables = root / "tables" / opts["run_id"]
    figures = root / "figures" / opts["run_id"]
    outputs = [
        tables / "metrics.csv",
        tables / "readability.csv",
        tables / "failures.csv",
        tables / "dataset.json",
        figures / "success.png",
        figures / "failures.png",
        folder / "provenance.json",
        folder / "examples.jsonl",
        folder / "audit.jsonl",
    ]
    sources = (
        {name: folder / "systems" / name for name in systems_for(config)}
        if combine
        else {"all": folder}
    )
    receipt = folder / "official.json"
    summary = {
        "status": "complete",
        "systems": list(systems_for(config)),
        "validated_programs": len({r["program_id"] for r in rows}),
        "inputs": {name: digest(source / "complete.json") for name, source in sources.items()},
    }
    if receipt.exists():
        # A successful rerun must never overwrite the original publication.
        expected = dict(summary, sha256={p.name: digest(p) for p in outputs})
        if read_json(receipt) != expected:
            raise Incompatible("Official report or inputs changed. Preserve the original files.")
        print(f"Verified existing report at {receipt}")
        return
    metrics, taxonomy, readability = aggregate(rows, opts["k"])
    for destination in (tables, figures):
        destination.mkdir(parents=True, exist_ok=True)
    for name, data in (("metrics", metrics), ("failures", taxonomy), ("readability", readability)):
        write_csv(tables / f"{name}.csv", data)
    first = [r for r in rows if r["rank"] == 1]
    sample = random.Random(opts["seed"]).sample(first, min(len(first), opts["audit_size"]))
    with (run_dir(opts) / "audit.jsonl").open("w") as handle:
        for row in sample:
            handle.write(json.dumps(dict(row, rating=None, notes="")) + "\n")
    examples = {}
    for row in rows:
        category = row["failure_reason"] or "success"
        examples.setdefault((row["system"], row["dataset"], category), dict(row, category=category))
    with (run_dir(opts) / "examples.jsonl").open("w") as handle:
        for row in examples.values():
            handle.write(json.dumps(row) + "\n")
    plot(figures, metrics, taxonomy)
    validation = read_json(folder / "validated" / "manifest.json")
    save(tables / "dataset.json", validation["distribution"])
    info = {"validation": validation, "systems": {}, "runtime_seconds": {}}
    for name, source in sources.items():
        manifest = read_json(source / "manifest.json")
        manifest.pop("programs")
        info["systems"][name] = {
            "generation": manifest,
            "completed": read_json(source / "complete.json"),
            "revisions": [read_json(p) for p in sorted(source.glob("*.revision.json"))],
        }
        if combine:
            info["systems"][name]["scoring"] = read_json(source / "scoring.json")
        if (source / "requests.jsonl").exists():
            info["api_usage"] = {
                part: usage_summary(read_jsonl(source / part / "requests.jsonl"))
                for part in ("probe", ".")
            }
    for log in (folder / "logs").glob("*.log.json"):
        stage = read_json(log)
        label = f"{stage['system'] or 'shared'}/{stage['stage']}"
        info["runtime_seconds"][label] = info["runtime_seconds"].get(label, 0) + stage["seconds"]
    save(folder / "provenance.json", info)
    save(receipt, dict(summary, sha256={p.name: digest(p) for p in outputs}))
    print(f"Wrote {tables} and {figures}")

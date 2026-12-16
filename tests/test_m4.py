"""Synthetic two-split M4 experiment. No network, compiler, weights or GPU."""

import csv
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from optimal_c.analysis.report import checked_rows
from optimal_c.baselines import generate, preflight, run
from optimal_c.data import PreparedRecord
from optimal_c.evaluator import SectionSizes, core
from optimal_c.training import SFTConfig
from optimal_c.training.data import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/eval.yaml"


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    cfg = yaml.safe_load(CONFIG.read_text())
    opts = cfg["evaluation"]
    opts.update(
        results_dir=str(tmp_path),
        run_id="m04",
        k=2,
        audit_size=3,
        readability={"max_line_length": 5},
        preflight={"asan_exebench": False},
    )
    opts["compiler_config"] = str(ROOT / opts["compiler_config"])
    for ds in opts["test_splits"]:
        path = tmp_path / f"{ds}.jsonl"
        opts["test_splits"][ds] = str(path)
        exe = ds == "exebench"
        rec = PreparedRecord(
            f"{ds}:test:1",
            ds,
            "test",
            "int f(){return 0;}\n",
            "exebench" if exe else "stdio",
            30,
            10,
            20,
            "q1",
            0,
            0,
            deps_code="typedef int T;" if exe else "",
        )
        path.write_text(json.dumps(rec.to_dict()) + "\n")
    for tag, settings in cfg["models"].items():
        settings["config"] = str(ROOT / settings["config"])
        model = SFTConfig.from_yaml(Path(settings["config"])).model.base_model_name
        adapter = tmp_path / tag
        adapter.mkdir()
        (adapter / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": model}))
        (adapter / "adapter_model.safetensors").write_bytes(b"fake")
        settings["adapter"] = str(adapter)
    cfg["baselines"]["commercial_llms"] = {"api": {"provider": "openai", "model": "fixture"}}
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(cfg))

    def fake_compile(code, deps, flag, compiler, **kwargs):
        if "bad" in code:
            return None, "synthetic error"
        o0, oz = (20, 10) if "shorter" in code else (30, 10)
        return SectionSizes(o0 if flag == "-O0" else oz, 0, 0, 1), ""

    def fake_tidy(cmd, **kwargs):
        source = Path(cmd[cmd.index("--") - 1])
        assert "--fix" in cmd and source.is_file()
        if "-include" in cmd:
            assert Path(cmd[cmd.index("-include") + 1]).read_text() == "typedef int T;"
        source.write_text("int shorter(){return 0;}")
        return SimpleNamespace(returncode=0)

    def fake_decode(model, tokenizer, batch, prompt, tokens, sampling):
        if not sampling and batch[0].dataset == "codenet":
            return ["bad;"]
        return ["```c\nint shorter(){return 0;}\n```"]

    monkeypatch.setattr(core, "compile_object_sizes", fake_compile)
    monkeypatch.setattr(core, "run_behavioral_tests", lambda *a: (None, ""))
    monkeypatch.setattr(run, "tool_versions", lambda *a, **kw: {})
    monkeypatch.setattr(generate, "subprocess", SimpleNamespace(run=fake_tidy))
    monkeypatch.setitem(sys.modules, "torch", Mock())
    monkeypatch.setattr(generate, "load_model_for_inference", Mock(return_value=(None, None)))
    monkeypatch.setattr(generate.val_eval, "decode_batch", fake_decode)
    backend = Mock()
    backend.generate_candidates.return_value = [[""]]
    monkeypatch.setattr(generate, "create_teacher_backend", Mock(return_value=backend))
    preflight.prepare(cfg)
    return path, cfg, tmp_path / "runs/m04"


def cli(number, path, *args):
    main = runpy.run_path(str(next((ROOT / "scripts").glob(f"0{number}_*.py"))))["main"]
    assert main(["--config", str(path), *args]) == 0


def test_distributed(experiment, monkeypatch, tmp_path):
    import shutil

    pytest.importorskip("matplotlib")
    path, cfg, folder = experiment
    cfg["models"]["qwen1.5b"]["batch_size"] = 2
    path.write_text(yaml.safe_dump(cfg))
    calls = []

    def decode(model, tokenizer, batch, prompt, tokens, sampling):
        calls.append((len(batch), bool(sampling)))
        return [f"int shorter(){{return {idx};}}" for idx in range(len(batch))]

    monkeypatch.setattr(generate.val_eval, "decode_batch", decode)
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **kw: "fake-tidy")
    name = "qwen1.5b_nft"
    cli(5, path, "--system", name)
    assert calls == [(2, False), (2, True)]
    local = folder / "systems" / name
    manifest = json.loads((local / "manifest.json").read_text())
    assert manifest["counts"] == {"exebench": 1, "codenet": 1}
    assert "torch" in manifest["environment"]["packages"]
    assert not manifest["tools"]
    cache = local / f"generated_{name}.jsonl"
    original = cache.read_bytes()
    cache.with_suffix(".sha256").unlink()
    cache.with_suffix(".pending").unlink()  # interrupt before recording the next intent
    cache.write_text(cache.read_text().splitlines()[0] + "\n")
    cli(5, path, "--system", name)
    assert cache.read_bytes() == original
    cfg["evaluation"]["results_dir"] = str(tmp_path / "colab")
    path.write_text(yaml.safe_dump(cfg))
    target = run.run_dir(cfg["evaluation"]) / "systems"
    shutil.copytree(local, target / name)
    shutil.copytree(folder / "validated", target.parent / "validated")
    cli(6, path, "--system", name)
    assert generate.load_model_for_inference.call_count == 2
    with pytest.raises(FileNotFoundError):
        cli(7, path, "--combine")
    for other in run.systems_for(cfg):
        if other != name:
            cli(5, path, "--system", other)
            cli(6, path, "--system", other)
    cli(7, path, "--combine")
    assert len(checked_rows(cfg, combine=True)) == 24
    bad = target / name / "manifest.json"
    manifest["sha256"]["codenet"] = "different"
    bad.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible"):
        cli(7, path, "--combine")


def test_provider_failures(monkeypatch):
    from optimal_c.teacher import backends

    opts = yaml.safe_load(CONFIG.read_text())["evaluation"]
    opts["k"] = 1
    rec = PreparedRecord(
        "fixture", "codenet", "val", "int main(){}", "stdio", 30, 10, 20, "q1", 0, 0
    )
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    request = Mock()
    monkeypatch.setattr(backends, "_post_json_with_retry", request)

    def attempt():
        return list(
            generate.candidates(
                "teacher", {"provider": "openai", "model": "fixture"}, opts, None, [(0, rec)], None
            )
        )

    request.return_value = {"choices": [{"message": {"content": " "}}]}
    assert attempt() == [[""]]
    for malformed in ({"choices": []}, {"choices": [{}]}):
        request.return_value = malformed
        with pytest.raises(RuntimeError):
            attempt()
    request.side_effect = RuntimeError("HTTP 429")
    with pytest.raises(RuntimeError, match="429"):
        attempt()


def test_full_experiment(experiment, tmp_path):
    pytest.importorskip("matplotlib")
    path, cfg, folder = experiment
    cli(5, path)
    assert not list(folder.glob("*_ft.jsonl"))
    assert generate.load_model_for_inference.call_count == 2
    cli(6, path)
    cli(7, path)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    for number in [5, 6, 7]:
        cli(number, path)
    assert all(p.read_bytes() == content for p, content in before.items())
    calls = generate.load_model_for_inference.call_args_list
    assert [call.args[1] for call in calls] == [
        None,
        None,
        *[Path(s["adapter"]) for s in cfg["models"].values()],
    ]
    assert generate.create_teacher_backend.return_value.generate_candidates.call_count == 4
    assert len(checked_rows(cfg)) == 24
    assert len(read_jsonl(folder / "audit.jsonl")) == 3
    assert {r["category"] for r in read_jsonl(folder / "examples.jsonl")} == {
        "success",
        "empty_or_invalid_source",
        "compile_error_o0",
        "gap_not_reduced",
    }
    assert all(
        not r["readability"]["passed_readability_gate"]
        for r in read_jsonl(folder / "data_succeed.jsonl")
    )
    tables = tmp_path / "tables/m04"
    metrics = list(csv.DictReader((tables / "metrics.csv").read_text().splitlines()))
    assert len(metrics) == 21
    overall = {r["system"]: r for r in metrics if r["dataset"] == "all"}
    assert overall["original"]["success_at_1"] == "0.0"
    assert overall["clang-tidy"]["success_at_1"] == "1.0"
    assert overall["api"]["test_pass_rate"] == "0.0"
    ft = overall["qwen7b_ft"]
    assert ft["success_at_1"] == ft["compile_pass_rate"] == "0.5"
    assert ft["success_at_k"] == "1.0"
    assert ft["mean_relative_gap_reduction"] == "0.25"
    assert len(list((tmp_path / "figures/m04").glob("*.png"))) == 2


def test_incomplete_and_stale_inputs(experiment):
    path, cfg, folder = experiment
    cli(5, path)
    cache = folder / "generated_api.jsonl"
    cache.with_suffix(".sha256").unlink()  # simulate interruption before completion
    cache.with_suffix(".pending").unlink()
    cache.write_text(cache.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="Incomplete"):
        run.run(path, evaluate=True)
    cli(5, path)
    cli(6, path)
    scores = folder / "data_failed.jsonl"
    data = scores.read_text()
    scores.write_text(data + data)
    with pytest.raises(ValueError, match="duplicate"):
        checked_rows(cfg)
    scores.write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        checked_rows(cfg)
    cfg["evaluation"]["seed"] += 1
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError, match="changed"):
        run.run(path)


def test_held_out_only(experiment):
    _, cfg, _ = experiment
    splits = cfg["evaluation"]["test_splits"]
    path = Path(splits["codenet"])
    data = path.read_text()
    path.write_text(data * 2)
    with pytest.raises(ValueError, match="duplicate"):
        run.load_test_records(splits)
    for field, value in [
        ("split", "train"),
        ("program_id", "codenet:val:1"),
        ("dataset", "exebench"),
    ]:
        path.write_text(json.dumps(dict(json.loads(data), **{field: value})))
        with pytest.raises(ValueError, match="Expected"):
            run.load_test_records(splits)


def test_unset_comparator_blocks_real_run():
    with pytest.raises(ValueError, match="commercial_llms"):
        run.load_config(CONFIG)


def test_compiler_version(monkeypatch):
    cfg = yaml.safe_load(CONFIG.read_text())
    compiler = core.CompilerConfig()
    probe = Mock(return_value="Ubuntu clang version 19.1.1 (fixture)")
    monkeypatch.setattr(run, "subprocess", SimpleNamespace(check_output=probe))
    assert len(run.tool_versions(cfg, compiler)) == 3
    probe.return_value = "Ubuntu clang version 19.1.10"
    with pytest.raises(RuntimeError, match="Expected"):
        run.tool_versions(cfg, compiler)


def test_scoring_resume_and_changed_candidate(experiment, monkeypatch):
    path, _, folder = experiment
    cli(5, path)
    original = run.score_program

    def fail_second(record, *args):
        if record.dataset == "exebench":
            raise RuntimeError("fixture interruption")
        return original(record, *args)

    monkeypatch.setattr(run, "score_program", fail_second)
    with pytest.raises(RuntimeError, match="fixture interruption"):
        cli(6, path)
    assert len(read_jsonl(folder / "scored.jsonl")) == 1
    probe = Mock(wraps=original)
    monkeypatch.setattr(run, "score_program", probe)
    cli(6, path)
    assert probe.call_count == 1
    cache = folder / "generated_api.jsonl"
    cache.write_text(cache.read_text().replace('""', '"changed"'))
    with pytest.raises(ValueError, match="Changed generation"):
        cli(6, path)


def test_metrics_preserve_m3_failure_rules():
    from optimal_c.analysis.report import aggregate

    rows = []
    for i, reason in enumerate([None, "test_timeout", "smaller_oz_larger_gap", "banned_construct"]):
        rows.append(
            {
                "system": "sys",
                "dataset": "codenet",
                "rank": 1,
                "program_id": str(i),
                "succeeded": reason is None,
                "failure_reason": reason,
                "orig_o0_text": 30,
                "orig_oz_text": 10,
                "orig_gap": 20,
                "relative_gap_reduction": 0.8,
                "readability": {"passed_readability_gate": True},
            }
        )
    metrics, failures, _ = aggregate(rows, 1)
    assert metrics[0]["compile_pass_rate"] == 0.75
    assert metrics[0]["test_pass_rate"] == 0.5
    assert metrics[0]["mean_relative_gap_reduction"] == 0.2
    assert metrics[0]["smaller_oz_larger_gap_rate"] == 0.25
    assert sum(r["count"] for r in failures if r["dataset"] == "all" and r["scope"] == "first") == 3


def test_shared_decoding(monkeypatch):
    from unittest.mock import MagicMock

    record = PreparedRecord(
        "id", "codenet", "test", "int main(){}", "stdio", 30, 10, 20, "q1", 0, 0
    )
    monkeypatch.setitem(sys.modules, "torch", MagicMock())
    model = MagicMock()
    model.parameters.return_value = iter([SimpleNamespace(device="cpu")])
    tokenizer = MagicMock()
    tokenizer.return_value.to.return_value = {"input_ids": SimpleNamespace(shape=(1, 17))}
    tokenizer.batch_decode.return_value = ["completion"]
    assert generate.val_eval.decode_batch(model, tokenizer, [record], "v1", 128) == ["completion"]
    assert tokenizer.padding_side == "left"
    assert model.generate.call_args.kwargs["do_sample"] is False
    assert model.generate.call_args.kwargs["max_new_tokens"] == 128
    assert model.generate.return_value.__getitem__.call_args.args[0][1] == slice(17, None)


def test_colab_launcher():
    doc = json.loads((ROOT / "notebooks/colab_eval.ipynb").read_text())
    for cell in doc["cells"]:
        if cell["cell_type"] == "code":
            assert not cell["outputs"]
            compile("".join(cell["source"]), cell["id"], "exec")

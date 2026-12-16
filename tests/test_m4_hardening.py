"""Offline M4 fault injection. Only the dedicated sanitizer regression uses Clang."""

import errno
import json
import os
import runpy
import shutil
import subprocess
import sys
import urllib.error
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from optimal_c.analysis.report import checked_rows
from optimal_c.baselines import openrouter, preflight, run, runtime, storage
from optimal_c.evaluator import CompilerConfig, FailureReason, ProgramSpec, harness
from optimal_c.training.data import read_jsonl
from tests.test_m4 import ROOT, cli

pytest_plugins = ["tests.test_m4"]

SUPERVISOR = ROOT / "scripts/08_full_m4.py"


def new_run(experiment):
    path, cfg, _ = experiment
    cfg["evaluation"].update(run_id="new", workers=1)
    for source in cfg["evaluation"]["test_splits"].values():
        file = Path(source)
        row = json.loads(file.read_text())
        file.write_text(
            "".join(
                json.dumps(dict(row, program_id=row["program_id"] + str(i), extra_metadata=i))
                + "\n"
                for i in range(3)
            )
        )
    path.write_text(yaml.safe_dump(cfg))
    return path, cfg, preflight.directory(cfg)


def test_multiple_exclusions_and_denominators(experiment, monkeypatch):
    path, cfg, folder = new_run(experiment)
    inputs = {
        filename: storage.digest(Path(filename))
        for filename in cfg["evaluation"]["test_splits"].values()
    }
    measure = preflight.measure_original_program

    def check(spec, compiler):
        if spec.program_id.endswith("0"):
            return None, FailureReason.TEST_OUTPUT_MISMATCH, "expected 248, got 255"
        if spec.dataset == "exebench" and spec.program_id.endswith("1"):
            return None, FailureReason.TEST_TIMEOUT, "test timed out"
        return measure(spec, compiler)

    monkeypatch.setattr(preflight, "measure_original_program", check)
    result = preflight.prepare(cfg)
    assert len(read_jsonl(folder / "preflight.jsonl")) == 6
    assert len(storage.read_json(folder / "exclusions.json")) == 3
    assert result["distribution"]["exebench"]["excluded"]["buckets"] == {"q1": 2}
    assert result["distribution"]["codenet"]["validated"]["n"] == 2
    assert read_jsonl(folder / "exebench_test.jsonl")[0]["extra_metadata"] == 2
    assert all(storage.digest(Path(p)) == h for p, h in inputs.items())
    monkeypatch.setattr(
        preflight, "measure_original_program", Mock(side_effect=AssertionError("repeat"))
    )
    assert preflight.prepare(cfg) == result
    cli(5, path)
    cli(6, path)
    rows = checked_rows(cfg)
    for name in run.systems_for(cfg):
        assert len([r for r in rows if r["rank"] == 1 and r["system"] == name]) == 3
    cfg["evaluation"]["preflight"]["expected_original_counts"] = {"exebench": 250, "codenet": 250}
    with pytest.raises(storage.Incompatible):
        preflight.prepare(cfg)
    cfg["evaluation"]["preflight"].pop("expected_original_counts")
    (folder / "exclusions.json").write_text("[]")
    with pytest.raises(storage.Incompatible, match="Changed"):
        checked_rows(cfg)


def test_preflight_resume_after_shared_failure(experiment, monkeypatch):
    _, cfg, folder = new_run(experiment)
    real = preflight.measure_original_program

    def broken(spec, compiler):
        if spec.program_id.endswith("1"):
            return None, FailureReason.COMPILE_ERROR_O0, "no space left on device"
        return real(spec, compiler)

    monkeypatch.setattr(preflight, "measure_original_program", broken)
    with pytest.raises(storage.SharedFailure):
        preflight.prepare(cfg)
    assert not (folder / "manifest.json").exists()
    assert len(read_jsonl(folder / "preflight.jsonl")) == 1
    spy = Mock(wraps=real)
    monkeypatch.setattr(preflight, "measure_original_program", spy)
    preflight.prepare(cfg)
    assert spy.call_count == 5
    assert storage.read_json(folder / "exclusions.json") == []


def test_unexpected_errors_and_bad_counts(experiment, monkeypatch):
    _, cfg, folder = new_run(experiment)
    policy = cfg["evaluation"]["preflight"]
    policy["expected_original_counts"] = {"codenet": 3, "exebench": 4}
    with pytest.raises(storage.Incompatible, match="counts"):
        preflight.prepare(cfg)
    cfg["evaluation"]["run_id"] = "fresh"
    policy.pop("expected_original_counts")
    monkeypatch.setattr(preflight, "measure_original_program", Mock(side_effect=TypeError("bug")))
    with pytest.raises(TypeError, match="bug"):
        preflight.prepare(cfg)
    assert not (folder / "manifest.json").exists()


def test_array_mismatch(experiment, monkeypatch):
    _, cfg, _ = experiment
    from dataclasses import replace

    rec = run.load_test_records(cfg["evaluation"]["test_splits"])[1]
    rec = replace(
        rec, exebench_io_pairs=({"input": [{"var": "histogram", "value": json.dumps([0] * 32)}]},)
    )

    def diagnostic(spec, code, config):
        assert config.diagnostic_asan and spec.exebench_io_pairs == rec.exebench_io_pairs
        return FailureReason.TEST_RUNTIME_ERROR, "ERROR: AddressSanitizer: heap-buffer-overflow"

    monkeypatch.setattr(harness, "run_behavioral_tests", diagnostic)
    result = preflight.check_original(rec, CompilerConfig(), True)
    assert result["array_lengths"] == {"histogram": [32]}
    assert result["failure"] == "asan_memory_error"
    assert not result["baseline"]


@pytest.mark.skipif(not shutil.which("clang-19"), reason="Real Clang/ASan regression runs on Colab")
def test_real_undersized_vector():
    code = "int get_histogram_limits(int *histogram){int sum=0;for(int i=0;i<256;i++)sum+=histogram[i];return sum;}"
    wrapper = """
#include "/tmp/pytmpfile_histogram.c"
#include <vector>
#include <nlohmann/json.hpp>
#include <fstream>
int main(int argc,char **argv){
    std::ifstream in(argv[1]);
    auto v=nlohmann::json::parse(in)["histogram"].get<std::vector<int>>();
    int sum=get_histogram_limits(v.data());
    std::ofstream(argv[2])<<nlohmann::json({{"sum",sum}});
}
"""
    spec = ProgramSpec(
        "fixture",
        "exebench",
        code,
        harness_type="exebench",
        exe_wrapper_code=wrapper,
        exebench_io_pairs=({"input": {"histogram": [1] * 32}, "output": {"sum": 32}},),
    )
    reason, detail = harness.run_behavioral_tests(spec, code, CompilerConfig(diagnostic_asan=True))
    assert reason == FailureReason.TEST_RUNTIME_ERROR and "heap-buffer-overflow" in detail, detail


@pytest.mark.parametrize("reason", [FailureReason.COMPILE_ERROR_O0, FailureReason.TEST_TIMEOUT])
def test_candidate_timeouts(experiment, monkeypatch, reason):
    from optimal_c.evaluator import core

    path, _, folder = experiment
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **kw: "fixture tidy")
    cli(5, path, "--system", "clang-tidy")
    if reason == FailureReason.COMPILE_ERROR_O0:
        monkeypatch.setattr(
            core, "compile_object_sizes", Mock(return_value=(None, "Object compilation timed out"))
        )
    else:
        monkeypatch.setattr(
            core, "run_behavioral_tests", Mock(return_value=(reason, "Test timed out"))
        )
    cli(6, path, "--system", "clang-tidy")
    failed = read_jsonl(folder / "systems/clang-tidy/data_failed.jsonl")
    assert len(failed) == 2 and all(r["failure_reason"] == reason.value for r in failed)


def test_journal_repair_and_corruption(tmp_path):
    path = tmp_path / "records.jsonl"
    j = storage.Journal(path, "dataset")
    j.append({"program_id": "one"})
    j.append({"program_id": "two"})
    original = path.read_bytes()
    path.write_bytes(original[:-7])
    assert storage.Journal(path, "dataset").rows == j.rows
    assert path.read_bytes() == original
    with pytest.raises(storage.Incompatible):
        storage.Journal(path, "another dataset")
    for bad in (original[:-10] + b"broken", original.replace(b"one", b"xyz"), original + b"{}"):
        path.write_bytes(bad)
        with pytest.raises(storage.Incompatible):
            storage.Journal(path, "dataset")
        assert path.read_bytes() == bad
    j.pending.unlink()
    path.write_bytes(original[:-3])
    with pytest.raises(storage.Incompatible):
        storage.Journal(path, "dataset")


def test_drive_transient_and_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(storage.time, "sleep", Mock())
    operation = Mock(side_effect=[OSError(errno.EIO, "Drive"), 42])
    assert storage.retry_io(operation) == 42
    permanent = Mock(side_effect=PermissionError(errno.EACCES, "Drive"))
    with pytest.raises(PermissionError):
        storage.retry_io(permanent)
    assert permanent.call_count == 1
    with (
        storage.writer(tmp_path, "worker"),
        pytest.raises(storage.SharedFailure),
        storage.writer(tmp_path, "worker"),
    ):
        pytest.fail("Two writers")
    with storage.writer(tmp_path, "worker"):
        pass


def answer(text="OK"):
    return {
        "model": openrouter.MODEL,
        "provider": "Alibaba",
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.001},
    }


def test_per_request_resume_and_budget(tmp_path, monkeypatch):
    monkeypatch.delenv("M4_RETRY_REQUEST", raising=False)
    prices = {"prompt": "0.000000195", "completion": "0.000000975"}
    monkeypatch.setattr(openrouter, "check_account", lambda: (Decimal("2.75"), prices))
    calls = Mock(side_effect=[answer(""), openrouter.ProviderError("lost connection")])
    monkeypatch.setattr(openrouter, "request", calls)
    args = ("pid", 1, [], 0, 1, 1024)
    client = openrouter.Client(tmp_path, "sealed")
    assert client.complete(0, *args) == ""
    with pytest.raises(openrouter.ProviderError, match="lost"):
        client.complete(1, *args)
    client = openrouter.Client(tmp_path, "sealed")
    assert client.complete(0, *args) == ""
    with pytest.raises(openrouter.ProviderError, match="possibly billed"):
        client.complete(1, *args)
    assert calls.call_count == 2
    assert openrouter.usage_summary(client.journal.rows)["cost_usd"] == "0.001"
    client.remaining = Decimal(0)
    client.prices = prices
    monkeypatch.setenv("M4_RETRY_REQUEST", storage.read_json(client.intent)["retry_id"])
    with pytest.raises(openrouter.Rejected):
        client.complete(1, *args)
    assert calls.call_count == 2
    client.remaining = Decimal(1)
    calls.side_effect = openrouter.ProviderError("second timeout")
    with pytest.raises(openrouter.ProviderError, match="second timeout"):
        client.complete(1, *args)
    with pytest.raises(openrouter.ProviderError, match="possibly billed"):
        client.complete(1, *args)
    assert calls.call_count == 3
    with pytest.raises(openrouter.ProviderError):
        openrouter.parse_response(dict(answer(), choices=[]))
    with pytest.raises(openrouter.ProviderError):
        openrouter.parse_response(dict(answer(), provider="different"))


@pytest.mark.parametrize("code,attempts", [(429, 3), (402, 1), (403, 1), (401, 1), (500, 1)])
def test_http_policy(monkeypatch, code, attempts):
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")
    monkeypatch.setattr(openrouter.time, "sleep", Mock())
    call = Mock(side_effect=urllib.error.HTTPError("url", code, "not-a-real-key", {}, None))
    monkeypatch.setattr(urllib.request, "urlopen", call)
    with pytest.raises(openrouter.ProviderError) as exc:
        openrouter.request("chat/completions", {"messages": []})
    assert "not-a-real-key" not in str(exc.value)
    assert call.call_count == attempts


def supervisor(tmp_path):
    cls = runpy.run_path(str(SUPERVISOR))["Session"]
    session = cls(
        SimpleNamespace(root=tmp_path, run_id="synthetic", workers=1, batch_size=1, key_stdin=False)
    )
    session.key = ""
    session.logs.mkdir(parents=True)
    return session


def test_system_failure_and_shared_failure(tmp_path, monkeypatch):
    session = supervisor(tmp_path)
    calls = []

    def execute(stage, system=None, command=None):
        calls.append((stage, system))
        return (stage, system) not in [("benchmark", "qwen1.5b_ft"), ("probe", None)]

    monkeypatch.setattr(session, "launch", execute)
    monkeypatch.setattr(session, "completed", lambda name: ("score", name) in calls)
    session.execute()
    assert ("score", "qwen7b_ft") in calls
    assert ("generate", "qwen1.5b_ft") not in calls
    assert ("generate", "comparator") not in calls
    assert ("report", None) not in calls
    assert session.state["systems"]["comparator"] == "failed"
    assert session.state["status"] == "partial"
    proc = supervisor(tmp_path / "proc")
    with pytest.raises(storage.SharedFailure):
        proc.launch(
            "preflight", command=[sys.executable, "-c", "raise RuntimeError('failed check')"]
        )
    assert proc.state["stages"][-1]["exit_code"] == 1
    assert "Traceback" in next(proc.logs.glob("*.log")).read_text()


def test_runtime_policy():
    assert runtime.temporary_download(TimeoutError())
    assert not runtime.temporary_download(RuntimeError("CUDA out of memory"))
    assert not runtime.temporary_download(ValueError("configuration"))
    assert runtime.temporary_download(ConnectionResetError())


def test_full_stage_sequence_and_resume(experiment, tmp_path, monkeypatch):
    """Use the actual stage functions and report, with a simulated Drive, GPU and API."""
    from copy import deepcopy

    pytest.importorskip("matplotlib")
    _, cfg, _ = experiment
    root = tmp_path / "drive"
    data = root / "data/processed"
    data.mkdir(parents=True)
    cfg["evaluation"]["k"] = 3
    for ds, source in cfg["evaluation"]["test_splits"].items():
        val = json.loads(Path(source).read_text())
        val.update(program_id=f"{ds}:val:1", split="val")
        (data / f"{ds}_val.jsonl").write_text(json.dumps(val) + "\n")
    for item in cfg["models"].values():
        meta = Path(item["adapter"]) / "adapter_config.json"
        storage.save(meta, dict(storage.read_json(meta), peft_type="LORA"))
    session = supervisor(root)
    storage.save(session.folder / "checkout.json", {"commit": run.environment()["git_commit"]})
    monkeypatch.setattr(runtime, "yaml", SimpleNamespace(safe_load=lambda _: deepcopy(cfg)))
    torch = sys.modules["torch"]
    torch.version.cuda = "fake"
    torch.cuda.get_device_name.return_value = "T4"
    torch.cuda.max_memory_allocated.return_value = 12345
    monkeypatch.setattr(harness, "run_behavioral_tests", lambda *a: (None, ""))
    monkeypatch.setattr(run.subprocess, "check_output", lambda *a, **kw: "clang-tidy")
    monkeypatch.setattr(
        openrouter,
        "check_account",
        lambda: (Decimal("2.75"), {"prompt": "0.000001", "completion": "0.000001"}),
    )
    api = Mock(return_value=answer("int shorter(){return 0;}"))
    monkeypatch.setattr(openrouter, "request", api)

    def stage(name, system=None, command=None):
        if name not in ("install", "regression"):
            runtime.stage(SimpleNamespace(**vars(session.args), stage=name, system=system))
        return True

    monkeypatch.setattr(session, "launch", stage)
    session.execute()
    assert session.state["status"] == "complete"
    assert storage.read_json(session.folder / "official.json")["validated_programs"] == 2
    assert api.call_count == 7
    report = session.folder / "provenance.json"
    timestamp = report.stat().st_mtime_ns
    session.execute()
    assert report.stat().st_mtime_ns == timestamp
    assert api.call_count == 7
    assert session.state["usage"]["saved"] == 6
    audit = session.folder / "audit.jsonl"
    audit.write_text("human edits")
    with pytest.raises(storage.Incompatible, match="Official report"):
        session.execute()
    assert audit.read_text() == "human edits"
    weights = Path(cfg["models"]["qwen7b"]["adapter"]) / "adapter_model.safetensors"
    weights.write_bytes(b"changed")
    with pytest.raises(storage.Incompatible):
        session.execute()


def test_full_notebook_and_subprocesses(tmp_path, monkeypatch):
    doc = json.loads((ROOT / "notebooks/colab_eval_full_m4.ipynb").read_text())
    sources = {c["id"]: "".join(c["source"]) for c in doc["cells"] if c["cell_type"] == "code"}
    for name, code in sources.items():
        compile(code, name, "exec")
    assert all(not c.get("outputs") for c in doc["cells"])
    ns = {}
    exec(sources["configuration"], ns)  # noqa: S102 - exercise checked-in notebook settings
    assert str(ns["ROOT"]) == "/content/drive/MyDrive/lean_c"
    assert ns["REPOSITORY"] == "DKunLee/Lean-C"
    assert ns["BRANCH"] == "main"
    assert "GITHUB_TOKEN" not in sources["checkout"] and "OPENROUTER_API_KEY" in sources["execution"]
    assert "git" in sources["checkout"] and "checkout.json" in sources["checkout"]
    assert "scripts/08_full_m4.py" in sources["execution"]
    assert (ROOT / "env/colab_setup.sh").exists()
    for cmd in [
        [sys.executable, str(SUPERVISOR), "--help"],
        [sys.executable, "-m", "optimal_c.baselines.runtime", "--help"],
    ]:
        subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})

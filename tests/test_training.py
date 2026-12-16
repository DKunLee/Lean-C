"""Stage 3 SFT data, leakage-guard, config, and val-metric tests (no GPU / torch needed)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from optimal_c.data import PreparedRecord
from optimal_c.evaluator import FailureReason
from optimal_c.teacher import extract_and_normalize_c_code
from optimal_c.training import (
    IGNORE_INDEX,
    HeldOutTestAccessError,
    SFTConfig,
    build_sft_examples,
    format_target,
    is_test_record,
    pad_batch,
    split_holdout,
    tokenize_example,
)
from optimal_c.training.val_eval import (
    load_val_records,
    render_comparison_markdown,
    summarize_scores,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _record(
    pid: str, split: str = "train", dataset: str = "codenet", group: str = ""
) -> PreparedRecord:
    return PreparedRecord(
        program_id=pid,
        dataset=dataset,
        split=split,
        source_code="int main(void) { int x = 1; return x - 1; }\n",
        harness_type="stdio",
        o0_text_bytes=40,
        oz_text_bytes=20,
        gap_bytes=20,
        gap_bucket="q0",
        o0_rodata_bytes=0,
        o0_data_bytes=0,
        stdio_tests=(("", ""),),
        source_group_id=group,
    )


def _pair(
    pid: str, code: str = "int main(void) {\n    return 0;\n}\n", **extra: Any
) -> dict[str, Any]:
    return {"program_id": pid, "succeeded": True, "candidate_code": code, **extra}


class FakeTokenizer:
    """Char-level tokenizer with a ChatML-style template (mimics Qwen's layout)."""

    eos_token = "<e>"
    pad_token_id = 0

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        text = "".join(f"<{m['role']}>{m['content']}<end>\n" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return text.replace("<assistant><assistant>", "<assistant>")

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [ord(c) for c in text]}


def test_format_target_round_trips_through_extractor() -> None:
    code = "int f(int a) {\n    return a + 1;\n}\n"
    assert extract_and_normalize_c_code(format_target(code)) == code


@pytest.mark.parametrize(
    ("pid", "split", "expected"),
    [
        ("codenet:train:p1:s1", "train", False),
        ("exebench:valid_real:0001", "val", False),
        ("exebench:test_real:0001", "", True),
        ("codenet:test:p1:s1", "", True),
        ("codenet:train:p1:s1", "codenet_test", True),
    ],
)
def test_is_test_record(pid: str, split: str, expected: bool) -> None:
    assert is_test_record(pid, split) is expected


def test_build_sft_examples_dedups_skips_and_uses_teacher_prompt() -> None:
    refs = {pid: _record(pid) for pid in ("codenet:train:p1:a", "codenet:train:p2:b")}
    rows = [
        _pair("codenet:train:p1:a"),
        _pair("codenet:train:p1:a", code="int main(void){return 1;}"),
        {"program_id": "codenet:train:p2:b", "succeeded": False, "candidate_code": "x"},
        _pair("codenet:train:p9:missing"),
        {"program_id": "codenet:train:p2:b", "succeeded": True, "rewritten_code": "   "},
    ]
    examples, stats = build_sft_examples(rows, refs)
    assert [ex.program_id for ex in examples] == ["codenet:train:p1:a"]
    assert stats.skipped_duplicate == 1
    assert stats.skipped_not_succeeded == 1
    assert stats.skipped_missing_reference == 1
    assert stats.skipped_empty_code == 1
    ex = examples[0]
    assert [m["role"] for m in ex.messages] == ["system", "user"]
    assert "Original C program to rewrite" in ex.messages[1]["content"]
    assert ex.target.startswith("```c\n") and "return 0;" in ex.target


def test_build_sft_examples_rejects_test_records() -> None:
    pid = "codenet:test:p1:a"
    with pytest.raises(HeldOutTestAccessError):
        build_sft_examples([_pair(pid)], {pid: _record(pid, split="test")})


def test_split_holdout_is_deterministic_and_group_aware() -> None:
    refs = {
        f"codenet:train:p{i // 3}:s{i}": _record(
            f"codenet:train:p{i // 3}:s{i}", group=f"p{i // 3}"
        )
        for i in range(300)
    }
    examples, _ = build_sft_examples([_pair(pid) for pid in refs], refs)
    train, held = split_holdout(examples, 0.1, seed=7)
    _train2, held2 = split_holdout(examples, 0.1, seed=7)
    assert [e.program_id for e in held] == [e.program_id for e in held2]
    assert len(train) + len(held) == 300 and 0 < len(held) < 90
    assert not {e.group_id for e in train} & {e.group_id for e in held}
    assert split_holdout(examples, 0.0)[1] == []


def test_tokenize_masks_prompt_and_respects_max_len() -> None:
    tok = FakeTokenizer()
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "prompt"}]
    item = tokenize_example(tok, msgs, "TARGET", max_seq_length=10_000)
    assert item is not None
    prompt_len = len(tok.apply_chat_template(msgs, add_generation_prompt=True))
    assert all(lab == IGNORE_INDEX for lab in item["labels"][:prompt_len])
    supervised = "".join(chr(t) for t in item["labels"][prompt_len:])
    assert supervised.startswith("TARGET<end>")
    assert tokenize_example(tok, msgs, "TARGET", max_seq_length=prompt_len) is None


def test_pad_batch() -> None:
    out = pad_batch(
        [
            {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
            {"input_ids": [5], "attention_mask": [1], "labels": [5]},
        ],
        pad_token_id=0,
    )
    assert out["input_ids"][1] == [5, 0, 0]
    assert out["attention_mask"][1] == [1, 0, 0]
    assert out["labels"][1] == [5, IGNORE_INDEX, IGNORE_INDEX]


@pytest.mark.parametrize("name", ["sft_t4.yaml", "sft_a100.yaml", "sft_t4_7b.yaml"])
def test_repo_sft_configs_parse(name: str) -> None:
    cfg = SFTConfig.from_yaml(REPO_ROOT / "configs" / name)
    t = cfg.training
    assert cfg.model.base_model_name.startswith("Qwen/Qwen2.5-Coder-")
    assert not (t.bf16 and t.fp16)
    assert t.save_steps % t.eval_steps == 0  # required by load_best_model_at_end
    assert all("test" not in p.name for p in cfg.val_eval.val_files)
    assert 0 < t.holdout_fraction < 0.5


@pytest.mark.parametrize("name", ["sft_t4.yaml", "sft_t4_7b.yaml"])
def test_t4_configs_avoid_bf16(name: str) -> None:
    cfg = SFTConfig.from_yaml(REPO_ROOT / "configs" / name)
    assert cfg.training.bf16 is False and cfg.training.fp16 is True
    assert cfg.model.bnb_4bit_compute_dtype == "float16"


def test_t4_7b_matches_a100_hyperparameters() -> None:
    t4 = SFTConfig.from_yaml(REPO_ROOT / "configs" / "sft_t4_7b.yaml")
    a100 = SFTConfig.from_yaml(REPO_ROOT / "configs" / "sft_a100.yaml")
    assert t4.model.base_model_name == a100.model.base_model_name
    assert t4.lora == a100.lora
    eff = lambda c: c.training.per_device_train_batch_size * c.training.gradient_accumulation_steps
    assert eff(t4) == eff(a100)
    assert t4.training.learning_rate == a100.training.learning_rate


def test_load_val_records_refuses_test_files(tmp_path: Path) -> None:
    path = tmp_path / "codenet_test.jsonl"
    path.write_text(json.dumps(_record("codenet:test:p:s", split="test").to_dict()) + "\n")
    with pytest.raises(ValueError, match="val-only"):
        load_val_records([path])

    sneaky = tmp_path / "codenet_val.jsonl"
    sneaky.write_text(json.dumps(_record("codenet:test:p:s", split="test").to_dict()) + "\n")
    with pytest.raises(HeldOutTestAccessError):
        load_val_records([sneaky])

    ok = tmp_path / "exebench_val.jsonl"
    ok.write_text(
        "".join(
            json.dumps(_record(f"exebench:valid_real:{i}", split="val").to_dict()) + "\n"
            for i in range(5)
        )
    )
    assert len(load_val_records([ok], limit=3)) == 3


def test_summarize_scores_metrics() -> None:
    rows = [
        {
            "dataset": "codenet",
            "succeeded": True,
            "failure_reason": None,
            "relative_gap_reduction": 0.5,
        },
        {
            "dataset": "codenet",
            "succeeded": False,
            "failure_reason": FailureReason.COMPILE_ERROR_O0.value,
            "relative_gap_reduction": 0.0,
        },
        {
            "dataset": "exebench",
            "succeeded": False,
            "failure_reason": FailureReason.TEST_OUTPUT_MISMATCH.value,
            "relative_gap_reduction": 0.0,
        },
        {
            "dataset": "exebench",
            "succeeded": False,
            "failure_reason": FailureReason.SMALLER_OZ_LARGER_GAP.value,
            "relative_gap_reduction": -0.3,
        },
    ]
    s = summarize_scores(rows)["overall"]
    assert s["n"] == 4
    assert s["success_at_1"] == pytest.approx(0.25)
    assert s["mean_relative_gap_reduction"] == pytest.approx(0.125)  # failures count as 0
    assert s["compile_pass_rate"] == pytest.approx(0.75)
    assert s["test_pass_rate"] == pytest.approx(0.5)
    assert s["smaller_oz_larger_gap_rate"] == pytest.approx(0.25)
    md = render_comparison_markdown({"qwen1.5b_ft": summarize_scores(rows)})
    assert "| `qwen1.5b_ft` | all | 4 | 25.00%" in md


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "train_sft_cli", REPO_ROOT / "scripts" / "04_train_sft.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_defaults_to_train_and_prepare_runs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cli = _load_script()
    assert cli.parse_args(["--config", "configs/sft_t4.yaml"]).command == "train"

    shards = tmp_path / "shards"
    shards.mkdir()
    pids = [f"codenet:train:p{i}:s{i}" for i in range(40)]
    (shards / "shard_0.jsonl").write_text(
        "".join(json.dumps(_record(p).to_dict()) + "\n" for p in pids)
    )
    pairs = tmp_path / "pairs.jsonl"
    pairs.write_text("".join(json.dumps(_pair(p)) + "\n" for p in pids))
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        f"training:\n  train_file: {pairs}\n  reference_shards_dir: {shards}\n  holdout_fraction: 0.1\n"
    )
    assert cli.main(["prepare", "--config", str(cfg)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["examples"] == 40 and out["train"] + out["holdout"] == 40


def test_cli_report(tmp_path: Path) -> None:
    cli = _load_script()
    runs = tmp_path / "runs"
    runs.mkdir()
    summary = summarize_scores(
        [
            {
                "dataset": "codenet",
                "succeeded": True,
                "failure_reason": None,
                "relative_gap_reduction": 0.4,
            }
        ]
    )
    (runs / "qwen1.5b_nft_summary.json").write_text(json.dumps(summary))
    assert (
        cli.main(["report", "--val-out-dir", str(runs), "--tables-dir", str(tmp_path / "t")]) == 0
    )
    assert "qwen1.5b_nft" in (tmp_path / "t" / "m03_val_metrics.md").read_text()

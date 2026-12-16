"""Core configuration, provenance row schemas, and protocols for Stage 2 teacher distillation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import yaml

REQUIRED_RAW_FIELDS: tuple[str, ...] = (
    "program_id",
    "shard_id",
    "dataset",
    "teacher_provider",
    "teacher_model",
    "teacher_license",
    "prompt_version",
    "original_code",
    "rewritten_code",
)

PERMISSIVE_OPEN_LICENSES: frozenset[str] = frozenset(
    {"apache-2.0", "mit", "bsd-3-clause", "bsd-2-clause"}
)


@dataclass(frozen=True)
class TeacherConfig:
    """Configuration for Stage 2 teacher generation, readability gating, and pair filtering."""

    prompt_version: str = "v1"
    pilot_size: int = 200
    temperature: float = 0.2
    top_p: float = 0.95
    max_new_tokens: int = 1024
    num_candidates: int = 1
    max_model_len: int = 4096
    shards_dir: Path = Path("data/teacher_pairs/shards")
    raw_dir: Path = Path("data/teacher_pairs/raw")
    filtered_dir: Path = Path("data/teacher_pairs/filtered")
    accepted_pairs_path: Path = Path("data/teacher_pairs/filtered/data_succeed.jsonl")
    failed_rewrites_path: Path = Path("data/teacher_pairs/filtered/data_failed.jsonl")
    open_weight_licenses: tuple[str, ...] = (
        "apache-2.0",
        "mit",
        "bsd-3-clause",
        "bsd-2-clause",
    )
    enforce_readability_gate: bool = True
    max_line_length: int = 240
    min_line_ratio_for_multiline: float = 0.15
    audit_sample_size: int = 30

    @classmethod
    def from_yaml(cls, path: Path) -> TeacherConfig:
        """Load teacher configuration from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Teacher config file not found: {yaml_path}")
        raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            msg = f"Expected YAML mapping in {yaml_path}, got {type(raw).__name__}"
            raise ValueError(msg)  # noqa: TRY004

        teacher = raw.get("teacher", {}) or {}
        paths = raw.get("paths", {}) or {}
        schema = raw.get("schema", {}) or {}
        readability = raw.get("readability", {}) or {}

        raw_licenses = schema.get("open_weight_licenses")
        if isinstance(raw_licenses, (list, tuple)) and raw_licenses:
            licenses = tuple(str(item).strip().lower() for item in raw_licenses if str(item).strip())
        else:
            licenses = cls.open_weight_licenses

        return cls(
            prompt_version=str(teacher.get("prompt_version", cls.prompt_version)),
            pilot_size=int(teacher.get("pilot_size", cls.pilot_size)),
            temperature=float(teacher.get("temperature", cls.temperature)),
            top_p=float(teacher.get("top_p", cls.top_p)),
            max_new_tokens=int(teacher.get("max_new_tokens", cls.max_new_tokens)),
            num_candidates=int(teacher.get("num_candidates", cls.num_candidates)),
            max_model_len=int(teacher.get("max_model_len", cls.max_model_len)),
            shards_dir=Path(paths.get("shards_dir", cls.shards_dir)),
            raw_dir=Path(paths.get("raw_dir", cls.raw_dir)),
            filtered_dir=Path(paths.get("filtered_dir", cls.filtered_dir)),
            accepted_pairs_path=Path(paths.get("accepted_pairs_path", cls.accepted_pairs_path)),
            failed_rewrites_path=Path(paths.get("failed_rewrites_path", cls.failed_rewrites_path)),
            open_weight_licenses=licenses,
            enforce_readability_gate=bool(
                readability.get("enforce_gate", cls.enforce_readability_gate)
            ),
            max_line_length=int(readability.get("max_line_length", cls.max_line_length)),
            min_line_ratio_for_multiline=float(
                readability.get("min_line_ratio_for_multiline", cls.min_line_ratio_for_multiline)
            ),
            audit_sample_size=int(readability.get("audit_sample_size", cls.audit_sample_size)),
        )


@dataclass(frozen=True)
class RawCandidateRow:
    """Uniform 9-field provenance row written by 02_generate_teacher.py (plus optional index/timing)."""

    program_id: str
    shard_id: int
    dataset: str
    teacher_provider: str
    teacher_model: str
    teacher_license: str
    prompt_version: str
    original_code: str
    rewritten_code: str
    candidate_index: int = 0
    generation_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dict preserving all 9 required schema fields."""
        payload: dict[str, Any] = {
            "program_id": self.program_id,
            "shard_id": self.shard_id,
            "dataset": self.dataset,
            "teacher_provider": self.teacher_provider,
            "teacher_model": self.teacher_model,
            "teacher_license": self.teacher_license,
            "prompt_version": self.prompt_version,
            "original_code": self.original_code,
            "rewritten_code": self.rewritten_code,
            "candidate_index": self.candidate_index,
        }
        if self.generation_seconds is not None:
            payload["generation_seconds"] = self.generation_seconds
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RawCandidateRow:
        """Validate all 9 required fields and deserialize a RawCandidateRow."""
        if not isinstance(data, dict):
            msg = f"Expected dict for RawCandidateRow, got {type(data).__name__}"
            raise ValueError(msg)  # noqa: TRY004
        missing = [field for field in REQUIRED_RAW_FIELDS if field not in data or data[field] is None]
        if missing:
            raise ValueError(f"Missing required raw teacher fields: {', '.join(missing)}")

        shard_raw = data["shard_id"]
        if isinstance(shard_raw, bool):
            raise ValueError("shard_id must be an integer, got bool")  # noqa: TRY004
        shard_id = int(shard_raw)
        if shard_id < 0:
            raise ValueError(f"shard_id must be >= 0, got {shard_id}")

        for str_field in (
            "program_id",
            "dataset",
            "teacher_provider",
            "teacher_model",
            "teacher_license",
            "prompt_version",
        ):
            val = data[str_field]
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"Field {str_field!r} must be a non-empty string")

        for code_field in ("original_code", "rewritten_code"):
            if not isinstance(data[code_field], str):
                raise ValueError(f"Field {code_field!r} must be a string")  # noqa: TRY004

        cand_idx_raw = data.get("candidate_index", 0)
        cand_idx = int(cand_idx_raw) if cand_idx_raw is not None else 0
        gen_sec_raw = data.get("generation_seconds")
        gen_sec = float(gen_sec_raw) if gen_sec_raw is not None else None

        return cls(
            program_id=data["program_id"].strip(),
            shard_id=shard_id,
            dataset=data["dataset"].strip(),
            teacher_provider=data["teacher_provider"].strip(),
            teacher_model=data["teacher_model"].strip(),
            teacher_license=data["teacher_license"].strip().lower(),
            prompt_version=data["prompt_version"].strip(),
            original_code=data["original_code"],
            rewritten_code=data["rewritten_code"],
            candidate_index=cand_idx,
            generation_seconds=gen_sec,
        )


@dataclass(frozen=True)
class ReadabilityMetrics:
    """Static readability comparison and anti-obfuscation gate verdict for (P, P')."""

    orig_loc: int
    cand_loc: int
    orig_max_line_len: int
    cand_max_line_len: int
    orig_avg_line_len: float
    cand_avg_line_len: float
    orig_avg_ident_len: float
    cand_avg_ident_len: float
    orig_max_nesting: int
    cand_max_nesting: int
    passed_readability_gate: bool
    readability_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize readability diagnostics to a JSON-compatible dictionary."""
        return {
            "orig_loc": self.orig_loc,
            "cand_loc": self.cand_loc,
            "orig_max_line_len": self.orig_max_line_len,
            "cand_max_line_len": self.cand_max_line_len,
            "orig_avg_line_len": self.orig_avg_line_len,
            "cand_avg_line_len": self.cand_avg_line_len,
            "orig_avg_ident_len": self.orig_avg_ident_len,
            "cand_avg_ident_len": self.cand_avg_ident_len,
            "orig_max_nesting": self.orig_max_nesting,
            "cand_max_nesting": self.cand_max_nesting,
            "passed_readability_gate": self.passed_readability_gate,
            "readability_reason": self.readability_reason,
        }


class TeacherBackend(Protocol):
    """Uniform batch generation protocol implemented by vLLM, HTTP APIs, and mock backends."""

    def generate_candidates(
        self,
        messages_batch: list[list[dict[str, str]]],
        *,
        num_candidates: int = 1,
        temperature: float = 0.2,
        top_p: float = 0.95,
        max_new_tokens: int = 1024,
    ) -> list[list[str]]:
        """Return `num_candidates` raw text completions per prompt message list in `messages_batch`."""
        ...

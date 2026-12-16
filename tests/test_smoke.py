"""Minimal scaffold smoke tests verifying package imports, configs, and notebook JSON."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_subpackages_importable() -> None:
    """All core optimal_c subpackages should import cleanly."""
    subpackages = [
        "optimal_c",
        "optimal_c.data",
        "optimal_c.evaluator",
        "optimal_c.teacher",
        "optimal_c.training",
        "optimal_c.baselines",
        "optimal_c.analysis",
    ]
    for name in subpackages:
        module = importlib.import_module(name)
        assert module is not None


def test_required_config_files_exist() -> None:
    """Expected starter YAML config files should exist in configs/."""
    expected = [
        "compiler.yaml",
        "data.yaml",
        "teacher.yaml",
        "sft_t4.yaml",
        "sft_a100.yaml",
        "eval.yaml",
    ]
    for filename in expected:
        path = REPO_ROOT / "configs" / filename
        assert path.is_file(), f"Missing config file: {path}"
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict) and parsed, f"Invalid YAML mapping: {path}"


def test_colab_notebooks_are_valid_json() -> None:
    """Colab launcher notebooks should be valid nbformat v4 JSON."""
    notebook_dir = REPO_ROOT / "notebooks"
    notebooks = sorted(notebook_dir.glob("*.ipynb"))
    names = {nb.name for nb in notebooks}
    assert names == {
        "colab_teacher_gen.ipynb",
        "colab_sft_train.ipynb",
        "colab_eval.ipynb",
        "colab_eval_full_m4.ipynb",
    }
    for nb_path in notebooks:
        parsed = json.loads(nb_path.read_text(encoding="utf-8"))
        assert parsed["nbformat"] == 4
        assert isinstance(parsed["cells"], list)

"""Packaging, CI workflow, wheel contents, and 3-bit-only policy tests."""

from __future__ import annotations

import re
import subprocess
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"
_FORBIDDEN_2BIT_RE = re.compile(r"(?:nano-q2|2bit|2-bit)", re.IGNORECASE)
_REQUIRED_WHEEL_ENTRIES = frozenset(
    {
        "noca_voice/_bundled_skills/noca-voice-ingress/SKILL.md",
        "noca_voice/core/cadence_runtime.py",
    }
)
_SCAN_SKIP_SUFFIXES = frozenset({".pyc", ".pyo", ".so", ".dylib", ".dll", ".whl"})


def _step_commands(job: dict[str, Any]) -> str:
    steps = job.get("steps", [])
    assert isinstance(steps, list)
    return "\n".join(str(step.get("run", "")) for step in steps if isinstance(step, dict))


def test_pyproject_declares_optional_extras() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]

    # No in-process MLX extra: upstream mlx-audio cannot run the 3-bit Cadence weights.
    assert extras == {"vad": ["onnxruntime"]}


def test_readme_never_installs_noca_voice_by_bare_pypi_name() -> None:
    # The name is unclaimed on PyPI, so a bare install would run whoever registers it.
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    bare_install = r"(?:uvx|uv tool install|pip install)\s+['\"]?noca-voice(?!\S* @ git\+)"
    assert not re.search(bare_install, readme)


def test_ci_workflow_valid_yaml_and_required_checks() -> None:
    raw = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    workflow = yaml.safe_load(raw)
    assert isinstance(workflow, dict)

    # PyYAML (YAML 1.1) parses bare "on" keys as boolean True.
    triggers = workflow.get("on") if "on" in workflow else workflow.get(True)
    assert isinstance(triggers, dict)
    assert triggers["push"]["branches"] == ["main"]
    assert "pull_request" in triggers

    jobs = workflow["jobs"]
    assert isinstance(jobs, dict)

    jobs_by_runner: dict[str, dict[str, Any]] = {}
    for job in jobs.values():
        if isinstance(job, dict) and isinstance(job.get("runs-on"), str):
            jobs_by_runner[job["runs-on"]] = job

    for runner in ("ubuntu-latest", "macos-15"):
        assert runner in jobs_by_runner, f"Missing CI job for {runner}"
        job = jobs_by_runner[runner]
        steps = job["steps"]

        uv_steps = [
            step
            for step in steps
            if isinstance(step, dict) and step.get("uses") == "astral-sh/setup-uv@v5"
        ]
        assert uv_steps, f"Missing astral-sh/setup-uv@v5 on {runner}"
        assert uv_steps[0]["with"]["enable-cache"] is True
        assert str(uv_steps[0]["with"]["python-version"]) == "3.12"

        commands = _step_commands(job)
        assert "uv sync --locked" in commands
        assert "uv run pytest -v" in commands
        assert "uv build --wheel" in commands
        assert "zipfile" in commands
        assert "noca_voice/_bundled_skills/noca-voice-ingress/SKILL.md" in commands
        assert "noca_voice/core/cadence_runtime.py" in commands

    ubuntu_commands = _step_commands(jobs_by_runner["ubuntu-latest"])
    assert "uv run ruff format --check ." in ubuntu_commands
    assert "uv run ruff check ." in ubuntu_commands
    assert "uv run mypy src" in ubuntu_commands


def test_wheel_build_includes_skill_and_cadence_runtime(tmp_path: Path) -> None:
    completed = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        f"uv build --wheel failed:\nstdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )

    wheels = sorted(tmp_path.glob("*.whl"))
    assert len(wheels) == 1, f"Expected 1 wheel in {tmp_path}, found {wheels}"

    with zipfile.ZipFile(wheels[0]) as archive:
        names = set(archive.namelist())

    missing = sorted(_REQUIRED_WHEEL_ENTRIES - names)
    assert not missing, f"Missing required entries in {wheels[0].name}: {missing}"


def test_no_2bit_references_in_repo() -> None:
    targets = [
        REPO_ROOT / "src",
        REPO_ROOT / "skills",
        REPO_ROOT / "README.md",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / ".github",
    ]
    violations: list[str] = []

    for target in targets:
        files = (
            [target] if target.is_file() else sorted(p for p in target.rglob("*") if p.is_file())
        )
        for path in files:
            if "__pycache__" in path.parts or path.suffix in _SCAN_SKIP_SUFFIXES:
                continue
            text = path.read_text(encoding="utf-8")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if _FORBIDDEN_2BIT_RE.search(line):
                    rel = path.relative_to(REPO_ROOT)
                    violations.append(f"{rel}:{lineno}: {line.strip()}")

    assert not violations, "Found forbidden 2-bit references:\n" + "\n".join(violations)

# -*- coding: utf-8 -*-
"""Tests for scripts/install.py and for Agent Skills format compliance.

Run:
    python -m pytest tests/test_install.py -q
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SKILL_ROOT = REPO_ROOT / "skills" / "russian-utr-skill"
INSTALLER = REPO_ROOT / "scripts" / "install.py"


def _load_installer():
    spec = importlib.util.spec_from_file_location("utr_install", INSTALLER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["utr_install"] = module
    spec.loader.exec_module(module)
    return module


inst = _load_installer()


def _make_package(root: Path) -> Path:
    """Create a minimal complete package for isolated installer tests."""
    package = root / "package"
    for relative in inst.REQUIRED_FILES:
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(relative, encoding="utf-8")
    return package


def _staging_dirs(target: Path) -> list[Path]:
    return list(target.parent.glob(".russian-utr-skill-*"))


# ---------------------------------------------------------------------------
# Agent Skills specification (https://agentskills.io/specification)
# ---------------------------------------------------------------------------

ALLOWED_KEYS = {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
NAME_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


def _frontmatter() -> dict[str, object]:
    """Parse the flat YAML subset used by SKILL.md without a YAML library."""
    text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert match, "SKILL.md must start with YAML frontmatter"
    data: dict[str, object] = {}
    current = None
    for line in match.group(1).splitlines():
        if line.startswith("  ") and current is not None:
            key, _, value = line.strip().partition(":")
            data.setdefault(current, {})[key] = value.strip().strip('"')  # type: ignore[union-attr]
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        current = key if not value else None
        data[key] = value.strip('"') if value else {}
    return data


def test_frontmatter_is_valid_yaml():
    yaml = pytest.importorskip("yaml")
    text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    match = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert match, "SKILL.md must start with YAML frontmatter"
    data = yaml.safe_load(match.group(1))
    assert isinstance(data, dict)
    assert data["name"] == SKILL_ROOT.name
    assert data["name"] == inst.SKILL_NAME


def test_frontmatter_uses_only_spec_keys():
    assert set(_frontmatter()) <= ALLOWED_KEYS


def test_name_follows_spec():
    name = _frontmatter()["name"]
    assert isinstance(name, str)
    assert 1 <= len(name) <= 64
    assert NAME_PATTERN.match(name)
    assert name == inst.SKILL_NAME
    assert name == SKILL_ROOT.name


def test_description_fits_limit():
    description = _frontmatter()["description"]
    assert isinstance(description, str)
    assert 1 <= len(description) <= 1024


def test_compatibility_fits_limit():
    compatibility = _frontmatter().get("compatibility", "x")
    assert isinstance(compatibility, str)
    assert 1 <= len(compatibility) <= 500


def test_metadata_is_string_map():
    metadata = _frontmatter().get("metadata", {})
    assert isinstance(metadata, dict)
    assert all(isinstance(value, str) for value in metadata.values())


def test_skill_body_is_harness_neutral():
    text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    for marker in ("Claude", ".claude", "~/.codex", "Bash tool", "Read tool"):
        assert marker not in text, marker


def test_skill_references_exist():
    text = (SKILL_ROOT / "SKILL.md").read_text(encoding="utf-8")
    for path in re.findall(r"`((?:references|scripts|examples)/[^\s`]+)`", text):
        assert (SKILL_ROOT / path).exists(), path


def test_single_canonical_skill_md():
    found = [
        path for path in REPO_ROOT.rglob("SKILL.md")
        if ".git" not in path.parts
    ]
    assert found == [SKILL_ROOT / "SKILL.md"]


def test_package_contains_all_runtime_files():
    for relative in inst.RUNTIME_ITEMS:
        assert (SKILL_ROOT / relative).exists(), relative
    for relative in inst.REQUIRED_FILES:
        assert (SKILL_ROOT / relative).is_file(), relative
    assert not (SKILL_ROOT / "tests").exists()


def test_root_and_package_licenses_are_identical():
    assert (REPO_ROOT / "LICENSE").read_bytes() == (SKILL_ROOT / "LICENSE").read_bytes()


def test_installer_source_is_the_canonical_package():
    assert inst.REPO_ROOT == REPO_ROOT
    assert inst.SOURCE == SKILL_ROOT


# ---------------------------------------------------------------------------
# Installer
# ---------------------------------------------------------------------------


def test_default_installs_shared_and_claude_dirs(tmp_path, capsys):
    assert inst.main(["--home", str(tmp_path)]) == 0
    for root in (".agents/skills", ".claude/skills"):
        target = tmp_path / root / "russian-utr-skill"
        assert (target / "SKILL.md").is_file()
        assert (target / "scripts" / "utr-lint.py").is_file()
        assert (target / "references" / "writing-rules.md").is_file()
        assert (target / "examples" / "before-after.md").is_file()
        assert (target / "requirements-optional.txt").is_file()
        assert (target / "LICENSE").is_file()
        assert not (target / "tests").exists()
        assert not (target / ".git").exists()
        assert not (target / "scripts" / "install.py").exists()
        assert list(target.rglob("SKILL.md")) == [target / "SKILL.md"]


def test_all_deduplicates_targets(tmp_path):
    found = inst.targets(list(inst.HARNESSES), tmp_path, None)
    assert len(found) == len(set(found))
    assert tmp_path / ".agents/skills/russian-utr-skill" in found


def test_project_scope(tmp_path, capsys):
    assert inst.main(["--harness", "opencode", "--project", str(tmp_path), "--home", "/nonexistent"]) == 0
    assert (tmp_path / ".opencode/skills/russian-utr-skill/SKILL.md").is_file()


def test_existing_target_needs_force(tmp_path, capsys):
    args = ["--harness", "pi", "--home", str(tmp_path)]
    assert inst.main(args) == 0
    target = tmp_path / ".pi/agent/skills/russian-utr-skill"
    (target / "original.txt").write_text("original", encoding="utf-8")
    assert inst.main(args) == 1
    assert (target / "original.txt").read_text(encoding="utf-8") == "original"
    assert inst.main([*args, "--force"]) == 0
    assert not (target / "original.txt").exists()
    assert (target / "SKILL.md").is_file()


def test_force_replaces_read_only_files(tmp_path, capsys):
    target = tmp_path / ".claude/skills/russian-utr-skill"
    objects = target / ".git" / "objects"
    objects.mkdir(parents=True)
    locked = objects / "pack"
    locked.write_text("x")
    locked.chmod(0o444)
    assert inst.main(["--harness", "claude", "--force", "--home", str(tmp_path)]) == 0
    assert not (target / ".git").exists()
    assert (target / "SKILL.md").is_file()
    assert not _staging_dirs(target)


def test_dry_run_changes_nothing(tmp_path, capsys):
    assert inst.main(["--harness", "all", "--dry-run", "--home", str(tmp_path)]) == 0
    assert not any(tmp_path.iterdir())


def test_list_prints_harnesses_and_changes_nothing(tmp_path, capsys):
    assert inst.main(["--list", "--home", str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert "russian-utr-skill" in output
    assert "codex" in output and "claude" in output
    assert not any(tmp_path.iterdir())


def test_link_creates_symlink_to_the_package(tmp_path, capsys):
    try:
        code = inst.main(["--harness", "codex", "--link", "--home", str(tmp_path)])
    except OSError:
        pytest.skip("symlinks are not available")
    if code != 0:
        pytest.skip("symlinks are not available")
    target = tmp_path / ".agents/skills/russian-utr-skill"
    assert target.is_symlink()
    assert target.resolve() == SKILL_ROOT.resolve()
    assert (target / "SKILL.md").is_file()


def test_force_replaces_legacy_link_to_repo_root(tmp_path, capsys):
    target = tmp_path / ".agents/skills/russian-utr-skill"
    target.parent.mkdir(parents=True)
    try:
        os.symlink(REPO_ROOT, target, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")
    legacy = target.resolve()
    assert legacy == REPO_ROOT.resolve()
    assert legacy != SKILL_ROOT.resolve()
    code = inst.main(["--harness", "codex", "--link", "--force", "--home", str(tmp_path)])
    assert code == 0
    assert target.is_symlink()
    assert target.resolve() == SKILL_ROOT.resolve()


def test_parent_symlink_into_source_is_rejected(tmp_path):
    package = _make_package(tmp_path)
    alias = tmp_path / "alias"
    try:
        os.symlink(package, alias, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks are not available")
    target = alias / "russian-utr-skill"
    with patch.object(inst, "SOURCE", package):
        with pytest.raises(OSError, match="исходника"):
            inst.install(target, link=False, force=True)
    assert not (package / "russian-utr-skill").exists()
    assert not _staging_dirs(package)


def test_unknown_harness_is_usage_error(capsys):
    with pytest.raises(SystemExit) as error:
        inst.main(["--harness", "nosuchagent"])
    assert error.value.code == 2


def test_installed_linter_runs(tmp_path, capsys):
    assert inst.main(["--harness", "agents", "--home", str(tmp_path)]) == 0
    linter = tmp_path / ".agents/skills/russian-utr-skill/scripts/utr-lint.py"
    result = subprocess.run([sys.executable, str(linter), "--selftest"], capture_output=True)
    assert result.returncode == 0, result.stderr


def test_incomplete_source_preserves_existing_installation(tmp_path):
    package = _make_package(tmp_path)
    (package / "scripts" / "utr-lint.py").unlink()
    target = tmp_path / "installed" / "russian-utr-skill"
    target.mkdir(parents=True)
    (target / "original.txt").write_text("original", encoding="utf-8")
    with patch.object(inst, "SOURCE", package):
        with pytest.raises(FileNotFoundError, match="utr-lint.py"):
            inst.install(target, link=False, force=True)
    assert (target / "original.txt").read_text(encoding="utf-8") == "original"
    assert not _staging_dirs(target)


def test_staging_failure_preserves_existing_installation(tmp_path):
    package = _make_package(tmp_path)
    target = tmp_path / "installed" / "russian-utr-skill"
    target.mkdir(parents=True)
    (target / "original.txt").write_text("original", encoding="utf-8")
    with patch.object(inst, "SOURCE", package):
        with patch.object(inst.shutil, "copy2", side_effect=OSError("disk full")):
            with pytest.raises(OSError, match="disk full"):
                inst.install(target, link=False, force=True)
    assert (target / "original.txt").read_text(encoding="utf-8") == "original"
    assert not _staging_dirs(target)


def test_activation_failure_restores_existing_installation(tmp_path):
    package = _make_package(tmp_path)
    target = tmp_path / "installed" / "russian-utr-skill"
    target.mkdir(parents=True)
    (target / "original.txt").write_text("original", encoding="utf-8")
    original_rename = Path.rename

    def fail_staged_rename(path, new_path):
        if path.name == "new":
            raise OSError("new installation cannot be activated")
        return original_rename(path, new_path)

    with patch.object(inst, "SOURCE", package):
        with patch.object(Path, "rename", fail_staged_rename):
            with pytest.raises(OSError, match="cannot be activated"):
                inst.install(target, link=False, force=True)
    assert (target / "original.txt").read_text(encoding="utf-8") == "original"
    assert not (target / "SKILL.md").exists()
    assert not _staging_dirs(target)


def test_copy_excludes_tests_git_and_python_cache(tmp_path):
    package = _make_package(tmp_path)
    for relative in ("tests", ".git", "__pycache__"):
        junk = package / "scripts" / relative
        junk.mkdir()
        (junk / "junk.txt").write_text("junk", encoding="utf-8")
    (package / "scripts" / "utr-lint.pyc").write_text("junk", encoding="utf-8")
    target = tmp_path / "installed" / "russian-utr-skill"
    with patch.object(inst, "SOURCE", package):
        inst.install(target, link=False, force=False)
    assert (target / "SKILL.md").is_file()
    assert not (target / "tests").exists()
    assert not (target / ".git").exists()
    assert not (target / "scripts" / "tests").exists()
    assert not (target / "scripts" / ".git").exists()
    assert not (target / "scripts" / "__pycache__").exists()
    assert not list(target.rglob("*.pyc"))

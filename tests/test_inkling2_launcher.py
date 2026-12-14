"""Installed Inkling 2 artifact selection and context defaults."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "tools/release/capy-serve-inkling2-mini.sh"
ARTIFACT = "capy-flash-inkling2-mini-nvfp4"


@pytest.fixture
def install(tmp_path):
    for suffix in ("", "-vision"):
        models = tmp_path / "models" / f"inkling2-mini{suffix}"
        models.mkdir(parents=True)
        (models / f"{ARTIFACT}{suffix}.ninfer").touch()
    release = tmp_path / "capy-flash-release"
    (release / "bin").mkdir(parents=True)
    shutil.copy(LAUNCHER, release)
    server = release / "bin" / "ninfer-serve"
    server.write_text(
        """#!/usr/bin/env bash
printf 'artifact=%s\\n' "$1"
shift
vision=0
while [ $# -gt 0 ]; do
  case $1 in
    --vision) vision=1 ;;
    --no-vision) vision=0 ;;
    --max-context) shift; printf 'context=%s\\n' "$1" ;;
  esac
  shift
done
printf 'vision=%s\\n' "$vision"
"""
    )
    server.chmod(0o755)
    (tmp_path / "current").symlink_to(release.name, target_is_directory=True)
    return tmp_path


def launch(install, vision, *args):
    env = {key: value for key, value in os.environ.items() if not key.startswith("NINFER_")}
    env.update(NINFER_VISION=vision, NINFER_DRAFTER="0")
    return subprocess.run(
        ["bash", install / "current" / LAUNCHER.name, *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    ("vision", "flags", "enabled"),
    [
        ("0", (), False),
        ("1", (), True),
        ("1", ("--vision", "--no-vision"), False),
        ("0", ("--no-vision", "--vision"), True),
    ],
)
def test_installed_artifact_and_context_follow_effective_vision(install, vision, flags, enabled):
    result = launch(install, vision, *flags)
    suffix = "-vision" if enabled else ""
    path = install / "models" / f"inkling2-mini{suffix}" / f"{ARTIFACT}{suffix}.ninfer"
    assert result.returncode == 0, result.stderr
    context = 196608 if enabled else 253952
    assert result.stdout.splitlines() == [f"artifact={path}", f"context={context}", f"vision={int(enabled)}"]
    assert f"using artifact {path}" in result.stderr


def test_missing_vision_artifact_prints_build_command_but_custom_path_wins(install):
    (install / "models" / "inkling2-mini-vision" / f"{ARTIFACT}-vision.ninfer").unlink()
    result = launch(install, "1")
    assert result.returncode == 2
    assert f"python3 tools/capy_flash/add_vision_inkling.py --dir {install}" in result.stderr

    custom = install / "custom.ninfer"
    custom.touch()
    result = launch(install, "0", str(custom), "--vision")
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [f"artifact={custom}", "context=196608", "vision=1"]

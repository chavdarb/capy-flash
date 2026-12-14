#!/usr/bin/env python3
"""Build or verify the local Inkling 2 Mini vision artifact."""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.artifact.reader import Artifact  # noqa: E402
from tools.artifact.schema import ResourceObject  # noqa: E402

ARTIFACT = "capy-flash-inkling2-mini-nvfp4-vision.ninfer"
COMPONENTS = ("text", "mtp", "vision", "dflash2")
BASE = "thinkingmachines/Inkling-2-Mini"
DRAFT = "incoai/Inkling-2-Mini-DFlash2"
DRAFT_REVISION = "4f9088ea66c21f2b99ed657d1941c306b03e84d2"
PROCESSOR = "processor_config.json"


def download(repo: str, directory: Path, *, revision: str | None = None) -> Path:
    command = ["hf", "download", repo, "--local-dir", str(directory)]
    if revision is not None:
        command.extend(["--revision", revision])
    subprocess.run(command, check=True)
    return directory


def validate(path: Path) -> None:
    with Artifact.open(path) as artifact:
        if len(artifact.directory.files) != 1:
            raise ValueError(f"{path}: expected a single-file artifact")
        components = artifact.directory.components
        if set(components) != set(COMPONENTS):
            raise ValueError(f"{path}: expected components {', '.join(COMPONENTS)}")
        processor_id = components["vision"].get("resources", {}).get(PROCESSOR)
        if not processor_id or not isinstance(artifact.object(processor_id), ResourceObject):
            raise ValueError(f"{path}: vision has no {PROCESSOR} resource")
        processor = json.loads(artifact.read_object(processor_id))
        if not isinstance(processor, dict) or not isinstance(processor.get("image_processor"), dict):
            raise ValueError(f"{path}: {PROCESSOR} requires an image_processor object")
        for obj in artifact.objects:
            artifact.object(obj.id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dir", type=Path, default=Path.home() / "capy-flash", help="capy-flash installation directory"
    )
    parser.add_argument("--checkpoint", type=Path, help="existing official Inkling 2 Mini checkpoint directory")
    parser.add_argument("--dflash2-checkpoint", type=Path, help="existing Inco DFlash2 checkpoint directory")
    parser.add_argument("--verify-only", action="store_true", help="validate the existing artifact without building it")
    args = parser.parse_args()
    model_dir = args.dir.expanduser().absolute() / "models" / "inkling2-mini-vision"
    output = model_dir / ARTIFACT

    try:
        if not args.verify_only:
            if output.exists() or output.is_symlink():
                raise FileExistsError(f"{output} already exists; use --verify-only to validate it")
            for path in (args.checkpoint, args.dflash2_checkpoint):
                if path is not None and not path.is_dir():
                    raise ValueError(f"checkpoint directory does not exist: {path}")
            cache = model_dir / "checkpoints"
            base = args.checkpoint or download(BASE, cache / "Inkling-2-Mini")
            draft = args.dflash2_checkpoint or download(
                DRAFT, cache / "Inkling-2-Mini-DFlash2", revision=DRAFT_REVISION
            )
            model_dir.mkdir(parents=True, exist_ok=True)
            # Validate before making the file visible to the launcher. A hard link publishes it
            # atomically and refuses to replace an artifact published by a concurrent build.
            with tempfile.TemporaryDirectory(prefix=".inkling2-vision-", dir=model_dir) as temp:
                staged = Path(temp) / ARTIFACT
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "tools.convert",
                        "--model",
                        str(base.resolve()),
                        "--recipe",
                        "inkling2_mini",
                        "--components",
                        ",".join(COMPONENTS),
                        "--source",
                        f"dflash2={draft.resolve()}",
                        "--device",
                        "cpu",
                        "--name",
                        "inkling-2-mini",
                        "--out",
                        str(staged),
                    ],
                    cwd=ROOT,
                    check=True,
                )
                validate(staged)
                output.hardlink_to(staged)
        else:
            validate(output)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"add_vision_inkling: {error}")
    print(f"Validated {output} ({', '.join(COMPONENTS)}, including {PROCESSOR})")


if __name__ == "__main__":
    main()

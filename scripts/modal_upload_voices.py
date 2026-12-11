"""Validate and upload only inference files; never upload merged weights or datasets."""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

import modal

ROOT = Path(__file__).resolve().parents[1]
ADAPTER_FILES = (
    "adapter_config.json", "adapter_model.safetensors", "voice_adapter.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
)


def stage_voices(source: Path, destination: Path) -> dict:
    if not source.is_dir():
        raise ValueError(f"Voice directory not found: {source}")
    for folder in sorted(source.iterdir()):
        if not folder.is_dir() or folder.name.startswith("."):
            continue
        adapter = folder / "adapter"
        if not adapter.is_dir():
            raise ValueError(f"{folder.name}: import the training bundle into adapter/ first")
        if (adapter / "extra_trainable.safetensors").exists():
            raise ValueError(f"{folder.name}: shared backbone requires pure LoRA")
        preset = folder / "voices_v3_turbo.json"
        if not preset.is_file():
            raise ValueError(f"{folder.name}: missing voices_v3_turbo.json")
        target = destination / folder.name
        (target / "adapter").mkdir(parents=True)
        shutil.copy2(preset, target / preset.name)
        for name in ADAPTER_FILES:
            path = adapter / name
            if path.is_file():
                shutil.copy2(path, target / "adapter" / name)
    # Import the dependency-free discovery module without importing the GPU SDK.
    spec = importlib.util.spec_from_file_location("voice_discovery", ROOT / "src/vieneu/adapter_voices.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    voices, errors = module.discover_voices(destination, "pnnbao-ump/VieNeu-TTS-v3-Turbo", "update")
    if errors or not voices:
        raise ValueError(f"Voice validation failed: {errors}")
    files = list(destination.rglob("*"))
    return {"voices": sorted(voices), "bytes": sum(p.stat().st_size for p in files if p.is_file())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "finetune/voices")
    parser.add_argument("--remote-path", default="/voices", help="Use a new versioned path for updates")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.remote_path.startswith("/") or ".." in args.remote_path.split("/"):
        parser.error("--remote-path must be an absolute Volume path without '..'")
    with tempfile.TemporaryDirectory(prefix="vieneu-modal-voices-") as temporary:
        staged = Path(temporary)
        report = stage_voices(args.source.resolve(), staged)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if args.dry_run:
            return
        volume = modal.Volume.from_name("vieneu-voices", create_if_missing=True)
        # No force: an existing release is never silently overwritten.
        with volume.batch_upload() as upload:
            upload.put_directory(str(staged), args.remote_path)
        print(f"Uploaded to vieneu-voices:{args.remote_path}")


if __name__ == "__main__":
    main()

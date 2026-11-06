"""Local fine-tuned voices sharing one v3 Turbo PyTorch backbone.

Bundles are imported once, without extracting datasets or full merged weights.
Only the checkpoint selected by the training notebook is imported.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path, PurePosixPath
import zipfile
from tempfile import TemporaryDirectory

logger = logging.getLogger(__name__)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prepare_voice(folder: Path) -> None:
    """Import a training bundle into adapter/ and a voice JSON at the voice root.

    Existing imported files are never overwritten. To replace a trained voice,
    use a new folder (or remove its previously imported adapter explicitly).
    """
    adapter = folder / "adapter"
    if not adapter.exists():
        bundles = sorted(folder.glob("*training_bundle*.zip"))
        if not bundles:
            return
        if len(bundles) != 1:
            raise ValueError("Có nhiều training bundle; hãy giữ một bundle trong mỗi thư mục giọng.")
        with zipfile.ZipFile(bundles[0]) as archive:
            manifests = [n for n in archive.namelist() if n.endswith("/notebook_manifest.json")]
            if len(manifests) != 1:
                raise ValueError("Training bundle thiếu notebook_manifest.json để xác định checkpoint.")
            manifest = json.loads(archive.read(manifests[0]))
            run = str(PurePosixPath(manifests[0]).parent)
            selected = PurePosixPath(manifest["selected_adapter"]).name
            prefix = f"{run}/{selected}/"
            files = {PurePosixPath(n).name: n for n in archive.namelist()
                     if n.startswith(prefix) and not n.endswith("/")
                     and PurePosixPath(n).parent == PurePosixPath(prefix)}
            for required in ("adapter_config.json", "adapter_model.safetensors"):
                if required not in files:
                    raise ValueError(f"Checkpoint {selected} thiếu {required}")
            if "extra_trainable.safetensors" in files:
                raise ValueError("Backbone chung hiện chỉ hỗ trợ LoRA; giọng này có weights unfreeze riêng.")
            # Write weights first; config is the completion marker for discovery.
            config = json.loads(archive.read(files["adapter_config.json"]))
            config["base_model_name_or_path"] = manifest["base_model"]
            with TemporaryDirectory(prefix=".adapter-import-", dir=folder) as temporary:
                staged = Path(temporary) / "adapter"
                staged.mkdir()
                for name, member in files.items():
                    if name in {"adapter_model.safetensors", "tokenizer.json", "tokenizer_config.json",
                                "special_tokens_map.json", "README.md"}:
                        (staged / name).write_bytes(archive.read(member))
                (staged / "voice_adapter.json").write_text(json.dumps({
                    "base_model": manifest["base_model"],
                    "model_subfolder": manifest.get("model_subfolder", "update"),
                    "selected_adapter": selected,
                }, indent=2), encoding="utf-8")
                (staged / "adapter_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
                staged.rename(adapter)

    voice_file = folder / "voices_v3_turbo.json"
    if voice_file.exists():
        return
    source = folder / "merged" / "voices_v3_turbo.json"
    if source.is_file():
        data = _read_json(source)
    else:
        archives = sorted(folder.glob("*merged.zip"))
        if len(archives) != 1:
            raise ValueError("Thiếu voices_v3_turbo.json hoặc một ZIP merged chứa embedding giọng.")
        with zipfile.ZipFile(archives[0]) as archive:
            members = [n for n in archive.namelist() if PurePosixPath(n).name == "voices_v3_turbo.json"]
            if len(members) != 1:
                raise ValueError("ZIP merged phải chứa một voices_v3_turbo.json.")
            data = json.loads(archive.read(members[0]))
    # Notebook's generic name would collide across separately trained voices.
    presets = data.get("presets", {})
    if len(presets) == 1 and next(iter(presets)) in ("Giong cua toi", "Giọng của tôi"):
        name = folder.name.replace("_", " ").title()
        data["presets"] = {name: next(iter(presets.values()))}
        data["default_voice"] = name
    voice_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def discover_voices(directory, base_model, model_subfolder="update"):
    """Return compatible local voice metadata, plus actionable import errors."""
    voices, errors = {}, []
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            prepare_voice(folder)
            adapter = folder / "adapter"
            if not adapter.is_dir():
                continue
            config = _read_json(adapter / "adapter_config.json")
            if not (adapter / "adapter_model.safetensors").is_file():
                raise ValueError("Thiếu adapter_model.safetensors")
            if (adapter / "extra_trainable.safetensors").exists():
                raise ValueError("Giọng có weights unfreeze; chỉ hỗ trợ adapter LoRA thuần.")
            manifest = (_read_json(adapter / "voice_adapter.json")
                        if (adapter / "voice_adapter.json").exists() else {})
            trained_base = manifest.get("base_model") or config.get("base_model_name_or_path")
            if trained_base != base_model or manifest.get("model_subfolder", "update") != model_subfolder:
                raise ValueError(f"Adapter cần backbone {trained_base!r}, không khớp {base_model!r}")
            if (config.get("peft_type") != "LORA" or config.get("bias", "none") != "none"
                    or config.get("modules_to_save")):
                raise ValueError("Chỉ hỗ trợ LoRA với bias=none.")
            data = _read_json(folder / "voices_v3_turbo.json")
            for name, preset in data.get("presets", {}).items():
                if name in voices:
                    raise ValueError(f"Tên giọng trùng: {name}")
                if len(preset.get("speaker_emb") or []) != 192:
                    raise ValueError(f"Giọng {name} cần speaker embedding 192 chiều.")
            for name, preset in data.get("presets", {}).items():
                voices[name] = dict(preset, adapter_path=str(adapter.resolve()))
        except (ValueError, KeyError, OSError, zipfile.BadZipFile) as exc:
            errors.append(f"{folder.name}: {exc}")
    return voices, errors


class VoiceAdapterManager:
    """Lazy-load adapters, keeping the original engine model and base weights.

    Callers hold the SDK inference lock through switching AND generation.
    CUDA graph/fused runtimes must not be used with these mutable LoRA layers.
    """

    def __init__(self, model):
        self.model = model
        self.peft_model = None
        self.loaded = {}
        self.active = None

    def activate(self, path):
        try:
            self._activate(path)
        except Exception:
            # Never leave a previous voice marked active after a failed switch.
            if self.peft_model is not None:
                self.peft_model.base_model.disable_adapter_layers()
            self.active = None
            raise

    def _activate(self, path):
        if path == self.active:
            return
        if path is None:
            if self.peft_model is not None:
                self.peft_model.base_model.disable_adapter_layers()
            self.active = None
            return
        from peft import PeftModel
        if path not in self.loaded:
            name = f"voice_{len(self.loaded)}"
            if self.peft_model is None:
                self.peft_model = PeftModel.from_pretrained(
                    self.model, path, adapter_name=name, is_trainable=False)
            else:
                self.peft_model.load_adapter(path, adapter_name=name, is_trainable=False)
            self.loaded[path] = name
        self.peft_model.base_model.enable_adapter_layers()
        self.peft_model.set_adapter(self.loaded[path])
        self.model.requires_grad_(False)
        self.peft_model.eval()
        self.active = path

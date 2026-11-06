"""Shared-backbone voice import, switching, and request isolation."""
import json
import threading
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from vieneu.adapter_voices import discover_voices, VoiceAdapterManager
from vieneu.v3turbo import V3TurboVieNeuTTS, _adapter_inference

BASE = "pnnbao-ump/VieNeu-TTS-v3-Turbo"


def make_bundle(root, name="Alan", selected="checkpoint-10", base=BASE):
    folder = root / name
    folder.mkdir()
    with zipfile.ZipFile(folder / "voice_training_bundle.zip", "w") as archive:
        archive.writestr("run/notebook_manifest.json", json.dumps({
            "selected_adapter": f"/kaggle/output/run/{selected}", "base_model": base,
        }))
        for checkpoint in ("adapter", "checkpoint-10"):
            archive.writestr(f"run/{checkpoint}/adapter_config.json", json.dumps({
                "base_model_name_or_path": "", "peft_type": "LORA", "bias": "none",
            }))
            archive.writestr(f"run/{checkpoint}/adapter_model.safetensors", checkpoint.encode())
        archive.writestr("../../outside.txt", "must not be extracted")
    with zipfile.ZipFile(folder / "voice_merged.zip", "w") as archive:
        archive.writestr("merged/voices_v3_turbo.json", json.dumps({
            "presets": {name: {"speaker_emb": [0.1] * 192, "codes": None}},
        }))
    return folder


def test_import_selected_checkpoint_and_refresh_is_idempotent(tmp_path):
    folder = make_bundle(tmp_path)
    voices, errors = discover_voices(tmp_path, BASE)
    assert not errors
    assert set(voices) == {"Alan"}
    weights = folder / "adapter/adapter_model.safetensors"
    assert weights.read_bytes() == b"checkpoint-10"
    stamp = weights.stat().st_mtime_ns
    assert not (tmp_path.parent / "outside.txt").exists()
    assert not (folder / "merged").exists()  # no duplicate full backbone
    assert discover_voices(tmp_path, BASE)[0] == voices
    assert weights.stat().st_mtime_ns == stamp
    make_bundle(tmp_path, "New voice")
    assert set(discover_voices(tmp_path, BASE)[0]) == {"Alan", "New voice"}


def test_incompatible_and_incomplete_voices_are_reported(tmp_path):
    make_bundle(tmp_path, "wrong", base="other/model")
    broken = tmp_path / "broken/adapter"
    broken.mkdir(parents=True)
    voices, errors = discover_voices(tmp_path, BASE)
    assert voices == {}
    assert len(errors) == 2
    assert any("không khớp" in e for e in errors)


def test_lora_switch_and_base_restore_with_real_peft(tmp_path):
    torch = pytest.importorskip("torch")
    peft = pytest.importorskip("peft")
    model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
    model[0].weight.data.fill_(1)
    # Export two distinct adapters from the same base architecture.
    for i in (1, 2):
        source = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False))
        wrapped = peft.get_peft_model(source, peft.LoraConfig(r=1, lora_alpha=1, target_modules=["0"]))
        layer = wrapped.base_model.model[0]
        layer.lora_A.default.weight.data.fill_(i)
        layer.lora_B.default.weight.data.fill_(i)
        wrapped.save_pretrained(tmp_path / str(i))
    manager = VoiceAdapterManager(model)
    x = torch.ones(1, 2)
    original = model(x).detach().clone()
    manager.activate(str(tmp_path / "1"))
    first = model(x).detach().clone()
    manager.activate(str(tmp_path / "2"))
    assert not torch.equal(model(x), first)
    manager.activate(None)
    assert torch.equal(model(x), original)
    manager.activate(str(tmp_path / "1"))
    assert torch.equal(model(x), first)
    assert len(manager.loaded) == 2
    with pytest.raises((ValueError, OSError)):
        manager.activate(str(tmp_path / "missing"))
    assert torch.equal(model(x), original)
    manager.activate(str(tmp_path / "1"))
    assert torch.equal(model(x), first)


def test_presets_dicts_and_cloning_select_correct_adapter():
    tts = object.__new__(V3TurboVieNeuTTS)
    calls = []
    tts._adapter_manager = SimpleNamespace(activate=calls.append)
    tts._preset_voices = {"Alan": {"speaker_emb": np.ones(192), "codes": None, "adapter_path": "alan"}}
    tts._voice_aliases = {"alias": "Alan"}
    tts._default_voice = "Alan"
    tts._enroll_reference = lambda *a, **k: (np.zeros(192), None)
    for voice in ("Alan", "alias", tts._preset_voices["Alan"], None):
        tts._resolve_ref(voice, None, False, False)
    tts._resolve_ref({"speaker_emb": np.zeros(192)}, None, False, False)
    tts._resolve_ref("Alan", "ref.wav", False, False)
    assert calls == ["alan"] * 4 + [None, None]


def test_stream_keeps_lock_until_closed_then_releases_it():
    class Service:
        _adapter_manager = True
        _adapter_lock = threading.Lock()

        @_adapter_inference
        def stream(self):
            yield 1
            yield 2

        @_adapter_inference
        def infer(self):
            return 3

    service = Service()
    stream = service.stream()
    assert next(stream) == 1
    started, completed = threading.Event(), threading.Event()

    def other_request():
        started.set()
        assert service.infer() == 3
        completed.set()

    thread = threading.Thread(target=other_request)
    thread.start()
    assert started.wait(2)
    assert not completed.wait(0.05)
    stream.close()
    assert completed.wait(2)
    thread.join()


def test_stream_can_be_closed_by_another_worker():
    class Service:
        _adapter_manager = True
        _adapter_lock = threading.Lock()

        @_adapter_inference
        def stream(self):
            yield 1

    service = Service()
    stream = service.stream()
    assert next(stream) == 1
    errors = []

    def close():
        try:
            stream.close()
        except Exception as exc:
            errors.append(exc)

    thread = threading.Thread(target=close)
    thread.start()
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert errors == []
    assert service._adapter_lock.acquire(blocking=False)
    service._adapter_lock.release()

"""HTTP coverage for shared LoRA profiles using real SDK voice discovery."""
import io
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
import yaml

from apps import openai_speech as api
from vieneu.v3turbo import V3TurboVieNeuTTS

BASE = "pnnbao-ump/VieNeu-TTS-v3-Turbo"


def add_voice(root, name):
    folder = root / name
    adapter = folder / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text(json.dumps({
        "base_model_name_or_path": BASE, "peft_type": "LORA", "bias": "none",
    }))
    (adapter / "adapter_model.safetensors").write_bytes(b"stand-in adapter")
    (folder / "voices_v3_turbo.json").write_text(json.dumps({
        "presets": {name: {"speaker_emb": [0.1] * 192, "codes": None}},
    }))
    return folder


class SharedSpeechModel(V3TurboVieNeuTTS):
    """Real discovery/reference resolution; replace only expensive synthesis."""
    def __init__(self, *, backbone_repo, adapter_voices_dir, model_subfolder, **kwargs):
        assert backbone_repo == BASE  # Hub IDs must not become filesystem paths.
        self.backend = "pytorch"
        self.backbone_repo = backbone_repo
        self.adapter_voices_dir = adapter_voices_dir
        self._adapter_model_subfolder = model_subfolder
        self._adapter_voice_names = set()
        self._adapter_lock = threading.Lock()
        self._voice_aliases = {}
        self._default_voice = "Base"
        self._preset_voices = {"Base": {"speaker_emb": np.zeros(192), "codes": None}}
        self.calls = []
        self._adapter_manager = SimpleNamespace(activate=self.calls.append)
        self.refresh_adapter_voices()

    def infer(self, text, voice=None, **kwargs):
        self._resolve_ref(voice, None, False, True)
        return np.full(48_000, 0.1, dtype=np.float32)


@pytest.fixture
def shared_profile(monkeypatch, tmp_path):
    voices = tmp_path / "voices"
    add_voice(voices, "Alan")
    add_voice(voices, "Đạt Phi 03")
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"backbone_configs": {"Shared LoRA": {
        "mode": "v3turbo", "repo": BASE, "backend": "pytorch",
        "adapter_voices_dir": "voices", "requires_cuda": True,
        "supports_streaming": False,
    }}}), encoding="utf-8")
    for key, value in {
        "VIENEU_MODEL_PROFILE": "Shared LoRA", "VIENEU_CONFIG_PATH": str(config),
        "VIENEU_HOME": str(tmp_path / "home"), "VIENEU_VOICE_PRO_ENABLED": "1",
        "VIENEU_API_KEY": "shared-test-key", "VIENEU_DEVICE": "auto", "VIENEU_BACKEND": "auto",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("VIENEU_ONNX_DIR", raising=False)
    monkeypatch.setattr(api, "Vieneu", lambda **kwargs: SharedSpeechModel(**kwargs))
    monkeypatch.setattr(api, "ENGINE", None)
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    elsewhere = tmp_path / "other-cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    return voices, config


def test_shared_profile_lists_all_voices_and_preserves_adapter_in_synthesis(shared_profile):
    voices, _ = shared_profile
    with TestClient(api.app, headers={"Authorization": "Bearer shared-test-key"}) as client:
        capability = client.get("/v1/tts/capabilities").json()
        assert capability["shared_backbone"] and capability["supports_voice_refresh"]
        assert capability["backbone_repo"] == BASE
        assert capability["max_streams"] == 1
        listing = client.get("/v1/voices").json()["data"]
        assert {v["id"] for v in listing} == {"Base", "Alan", "Đạt Phi 03"}
        assert all("adapter_path" not in v for v in listing)
        for voice in ("Alan", "Đạt Phi 03", "Base", "Alan"):
            result = client.post("/v1/tts", json={"text": "Xin chào", "voice": voice, "format": "wav"})
            assert result.status_code == 200
            audio, rate = sf.read(io.BytesIO(result.content))
            assert rate == 48_000 and len(audio) == 48_000
            expected = str((voices / voice / "adapter").resolve()) if voice != "Base" else None
            assert api.ENGINE.tts.calls[-1] == expected


def test_refresh_adds_voices_without_reloading_model_and_reports_invalid_folders(shared_profile):
    voices, _ = shared_profile
    with TestClient(api.app, headers={"Authorization": "Bearer shared-test-key"}) as client:
        model = api.ENGINE.tts
        model_id = client.get("/v1/models").json()["data"][0]["id"]
        add_voice(voices, "New voice")
        (voices / "broken/adapter").mkdir(parents=True)
        assert "New voice" not in {v["id"] for v in client.get("/v1/voices").json()["data"]}
        result = client.post("/v1/voices/refresh")
        assert result.status_code == 200 and result.headers["X-Request-Id"]
        assert "New voice" in result.json()["adapter_voices"]
        assert len(result.json()["errors"]) == 1
        assert {v["id"] for v in client.get("/v1/voices").json()["data"]} == {"Base", "Alan", "Đạt Phi 03", "New voice"}
        assert client.post("/v1/tts", json={"text": "Xin chào", "voice": "New voice", "format": "wav"}).status_code == 200
        assert api.ENGINE.tts is model
        assert client.get("/v1/models").json()["data"][0]["id"] == model_id
        unauthenticated = client.post("/v1/voices/refresh", headers={"Authorization": "Bearer wrong"})
        assert unauthenticated.status_code == 401
        assert unauthenticated.json()["error"]["request_id"]


def test_refresh_removes_missing_adapter_and_registry_survives_restart(shared_profile, monkeypatch):
    voices, _ = shared_profile
    folder = voices / "Alan"
    with TestClient(api.app, headers={"Authorization": "Bearer shared-test-key"}) as client:
        folder.rename(voices.parent / "archived-alan")
        result = client.post("/v1/voices/refresh")
        assert result.status_code == 200
        assert "Alan" not in {v["id"] for v in result.json()["data"]}
        response = client.post("/v1/tts", json={"text": "Xin chào", "voice": "Alan"})
        assert response.status_code == 404
    monkeypatch.setattr(api, "ENGINE", None)
    with TestClient(api.app, headers={"Authorization": "Bearer shared-test-key"}) as client:
        assert {v["id"] for v in client.get("/v1/voices").json()["data"]} == {"Base", "Đạt Phi 03"}


def test_removing_adapter_while_stopped_does_not_prevent_restart(shared_profile, monkeypatch):
    voices, _ = shared_profile
    with TestClient(api.app, headers={"Authorization": "Bearer shared-test-key"}):
        pass
    (voices / "Alan").rename(voices.parent / "archived-alan")
    monkeypatch.setattr(api, "ENGINE", None)
    with TestClient(api.app, headers={"Authorization": "Bearer shared-test-key"}) as client:
        assert "Alan" not in {v["id"] for v in client.get("/v1/voices").json()["data"]}


def test_shared_profile_rejects_streaming_configuration(shared_profile):
    _, config = shared_profile
    data = yaml.safe_load(config.read_text())
    data["backbone_configs"]["Shared LoRA"]["supports_streaming"] = True
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="supports_streaming: false"):
        with TestClient(api.app):
            pass

"""The web must select LoRA weights, not just a voice's reference embedding."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from apps import gradio_main as web
from vieneu.v3turbo import V3TurboVieNeuTTS


@pytest.mark.parametrize("use_batch", [False, True])
@pytest.mark.parametrize("mode", ["preset_mode", "custom_mode"])
def test_web_standard_activates_selected_adapter(use_batch, mode):
    active = {"path": "previous"}
    calls = []
    preset = {"speaker_emb": np.zeros(192), "codes": None, "adapter_path": "selected"}
    sdk = object.__new__(V3TurboVieNeuTTS)
    sdk._adapter_manager = SimpleNamespace(activate=lambda path: active.update(path=path))
    sdk._preset_voices = {"selected": preset}
    sdk._voice_aliases = {}
    sdk._default_voice = "selected"
    sdk._enroll_reference = lambda *a, **k: (np.zeros(192), None)
    sdk.encode_reference = lambda *a, **k: (np.zeros(192), None)

    def engine_infer(**kwargs):
        calls.append(active["path"])
        return np.zeros(480, dtype=np.float32)

    def infer(text, voice=None, ref_audio=None, **kwargs):
        sdk._resolve_ref(voice, ref_audio, True, True)
        return engine_infer()

    sdk.engine = SimpleNamespace(device=SimpleNamespace(type="cuda"), infer=engine_infer)
    sdk.infer = infer
    sdk.sample_rate = 48000
    sdk.adapter_voices_dir = "voices"
    with patch.multiple(
        web, tts=sdk, model_loaded=True, current_backbone="v3-shared",
        current_codec="test", CODEC_CONFIGS={"test": {"use_preencoded": False}},
        resolve_voice_id=lambda value: value,
        normalize_to_chunks_v3_with_gaps=lambda *a, **k: (["one", "two"], [0.15]),
        cleanup_gpu_memory=lambda: None,
    ), patch("vieneu_utils.phonemize_text.phonemize_text_with_emotions", return_value="one"):
        results = list(web.synthesize_speech(
            "one two", "selected", "reference.wav" if mode == "custom_mode" else None,
            "", mode, "Standard (Một lần)",
            use_batch, 8, 0.8, 256,
        ))
    for path, _ in results:
        if path:
            Path(path).unlink(missing_ok=True)
    expected = "selected" if mode == "preset_mode" else None
    assert calls == [expected, expected], results


def test_web_conversation_routes_each_cuda_voice_through_sdk():
    calls = []
    sdk = SimpleNamespace(
        engine=SimpleNamespace(device=SimpleNamespace(type="cuda")),
        adapter_voices_dir="voices", sample_rate=48000, _default_voice="first",
        infer=lambda text, voice, **kwargs: (
            calls.append(voice) or np.zeros(480, dtype=np.float32)),
    )
    with patch.multiple(web, tts=sdk, cleanup_gpu_memory=lambda: None):
        web._STOP_EVENT.clear()
        results = list(web._synthesize_conversation_v3(
            [{"speaker": "A", "text": "one"}, {"speaker": "B", "text": "two"}],
            {"a": {"voice": "first"}, "b": {"voice": "second"}}, 0.8, 256, 0,
        ))
    for path, _ in results:
        if path:
            Path(path).unlink(missing_ok=True)
    assert calls == ["first", "second"], results

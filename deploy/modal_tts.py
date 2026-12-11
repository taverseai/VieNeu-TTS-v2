"""Deploy the existing shared-LoRA FastAPI service: modal deploy deploy/modal_tts.py."""
import os
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP_NAME = os.environ.get("VIENEU_MODAL_APP", "vieneu-tts")
VOICES_PATH = os.environ.get("VIENEU_MODAL_VOICES_PATH", "/voices")
GPU = os.environ.get("VIENEU_MODAL_GPU", "T4")

app = modal.App(APP_NAME)
voices_volume = modal.Volume.from_name("vieneu-voices")
cache_volume = modal.Volume.from_name("vieneu-model-cache")
state_volume = modal.Volume.from_name(f"{APP_NAME}-state", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libgomp1")
    .uv_sync(str(ROOT), extras=["cuda"], extra_options="--no-dev")
    .env({
        "PYTHONPATH": "/app/src:/app",
        "HF_HOME": "/model-cache/huggingface",
        "VIENEU_HOME": "/state/vieneu",
        "VIENEU_CONFIG_PATH": "/app/modal-profile.json",
        "VIENEU_MODEL_PROFILE": "modal-shared-lora",
        "VIENEU_BACKBONE": "v3turbo",
        "VIENEU_BACKEND": "pytorch",
        "VIENEU_DEVICE": "cuda",
        "VIENEU_VOICE_PRO_ENABLED": "1",
        "VIENEU_TTS_TIMEOUT": "90",
        "VIENEU_MAX_AUDIO_SECONDS": "90",
        "VIENEU_MODAL_VOICES_PATH": VOICES_PATH,
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_dir(ROOT / "src", "/app/src", ignore=["**/__pycache__/**", "**/*.pyc"])
    .add_local_dir(ROOT / "apps", "/app/apps", ignore=["**/__pycache__/**", "**/*.pyc"])
)


@app.function(
    image=image,
    gpu=GPU,
    cpu=2,
    memory=8192,
    min_containers=int(os.environ.get("VIENEU_MODAL_MIN_CONTAINERS", "0")),
    max_containers=1,
    scaledown_window=300,
    timeout=1200,
    volumes={"/voice-data": voices_volume, "/model-cache": cache_volume, "/state": state_volume},
    secrets=[modal.Secret.from_name("vieneu-api", required_keys=["VIENEU_API_KEY"])],
)
@modal.asgi_app()
def api():
    import json
    import posixpath

    voice_root = Path("/voice-data") / os.environ["VIENEU_MODAL_VOICES_PATH"].lstrip("/")
    if not voice_root.is_dir():
        raise RuntimeError(f"Upload voices before starting the API: missing {voice_root}")
    # JSON is valid YAML and avoids replacing the user's local config.yaml.
    Path("/app/modal-profile.json").write_text(json.dumps({"backbone_configs": {
        "modal-shared-lora": {
            "mode": "v3turbo", "repo": "pnnbao-ump/VieNeu-TTS-v3-Turbo",
            "backend": "pytorch", "requires_cuda": True,
            "model_subfolder": "update", "supports_streaming": False,
            "adapter_voices_dir": posixpath.normpath(str(voice_root)),
        }
    }}), encoding="utf-8")
    from vieneu.adapter_voices import discover_voices

    voices, errors = discover_voices(voice_root, "pnnbao-ump/VieNeu-TTS-v3-Turbo", "update")
    if errors or not voices:
        raise RuntimeError(f"Invalid or empty LoRA voices: {errors}")
    from apps.openai_speech import app as web_app

    return web_app

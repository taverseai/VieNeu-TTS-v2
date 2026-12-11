# Repository guidance

- For deploying the shared-backbone LoRA TTS API to Modal, follow
  [docs/modal-deployment.vi.md](docs/modal-deployment.vi.md).
- Modal entrypoint: `deploy/modal_tts.py`. Upload validated inference-only voice
  files with `scripts/modal_upload_voices.py`; keep datasets, merged models,
  credentials, and local environments out of deployment uploads.
- Preserve unrelated user changes. Never commit credentials or `.runtime/` files.

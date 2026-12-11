"""Check a deployed TTS endpoint without printing its API key."""
import argparse
import io
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--key-file", type=Path, default=Path(".runtime/modal-api-key.txt"))
    parser.add_argument("--voice", action="append", help="Exact API voice ID; repeat to check switching")
    args = parser.parse_args()
    base = args.url.rstrip("/")
    if not base.startswith("https://"):
        parser.error("Use the deployed HTTPS URL")
    key = args.key_file.read_text(encoding="utf-8").strip()
    if not key:
        parser.error("API key file is empty")

    def request(path, body=None, authenticated=True):
        headers = {"Accept": "application/json", "User-Agent": "VieNeu-Modal-Smoke/1.0"}
        if authenticated:
            headers["Authorization"] = "Bearer " + key
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(base + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=1200) as response:
            return response.read()

    print("Waiting for GPU/model startup...", flush=True)
    started = time.monotonic()
    health = json.loads(request("/health", authenticated=False))
    try:
        request("/v1/voices", authenticated=False)
    except urllib.error.HTTPError as exc:
        if exc.code != 401:
            raise
    else:
        raise RuntimeError("Unauthenticated voices request did not return 401")
    capabilities = json.loads(request("/v1/tts/capabilities"))
    assert capabilities["shared_backbone"] is True, capabilities
    assert capabilities["supports_streaming"] is False, capabilities
    assert capabilities["supports_voice_refresh"] is True, capabilities
    voices = json.loads(request("/v1/voices"))["data"]
    ids = [voice["id"] for voice in voices]
    selected = args.voice or ids[:1]
    output = Path(".runtime")
    output.mkdir(exist_ok=True)
    samples = []
    for index, voice in enumerate(selected, 1):
        if voice not in ids:
            raise ValueError(f"Unknown voice: {voice}; available: {ids}")
        audio = request("/v1/tts", {"text": "Xin chào, đây là giọng đọc VieNeu chạy trên Modal.",
                                    "voice": voice, "format": "wav"})
        with wave.open(io.BytesIO(audio), "rb") as wav:
            duration = wav.getnframes() / wav.getframerate()
            if duration <= 0:
                raise RuntimeError("Empty audio")
        path = output / f"modal-sample-{index}.wav"
        path.write_bytes(audio)
        samples.append({"voice": voice, "seconds": round(duration, 3), "path": str(path)})
        print(f"Audio OK: {voice}, {duration:.2f}s", flush=True)
    report = {"url": base, "health": health, "capabilities": capabilities,
              "voice_ids": ids, "samples": samples,
              "total_seconds": round(time.monotonic() - started, 2), "auth_401": True}
    (output / "modal-smoke-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

from pathlib import Path

import requests

from commons.constants import OPENAI_API_KEY, OPENAI_HOST

# https://developers.openai.com/api/docs/guides/speech-to-text

TASK_DIR = Path(__file__).resolve().parent
AUDIO_PATH = TASK_DIR / "audio_sample.mp3"
TRANSCRIPTION_MODELS = ("whisper-1", "gpt-4o-transcribe")


def transcribe(model: str, audio_path: Path = AUDIO_PATH) -> str:
    with audio_path.open("rb") as audio_file:
        response = requests.post(
            url=f"{OPENAI_HOST}/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            data={"model": model},
            files={"file": (audio_path.name, audio_file, "audio/mpeg")},
            timeout=120,
        )
    if response.status_code != 200:
        raise Exception(f"HTTP {response.status_code}: {response.text}")
    return response.json()["text"]


def transcribe_with_both_models() -> dict[str, str]:
    return {model: transcribe(model) for model in TRANSCRIPTION_MODELS}


if __name__ == "__main__":
    for model, text in transcribe_with_both_models().items():
        print(f"{model}: {text}")

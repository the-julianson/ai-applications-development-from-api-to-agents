from pathlib import Path

import requests

from commons.constants import OPENAI_API_KEY, OPENAI_HOST


class Voice:
    alloy: str = "alloy"
    ash: str = "ash"
    ballad: str = "ballad"
    coral: str = "coral"
    echo: str = "echo"
    fable: str = "fable"
    nova: str = "nova"
    onyx: str = "onyx"
    sage: str = "sage"
    shimmer: str = "shimmer"


# https://developers.openai.com/api/docs/guides/text-to-speech

TASK_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = TASK_DIR / "speech.mp3"
TTS_MODEL = "gpt-4o-mini-tts"
TTS_TEXT = "Why can't we say that black is white?"
TTS_INSTRUCTIONS = "Speak in a cheerful and positive tone."


def synthesize_speech(
    text: str = TTS_TEXT,
    voice: str = Voice.coral,
    instructions: str = TTS_INSTRUCTIONS,
    output_path: Path = OUTPUT_PATH,
) -> Path:
    response = requests.post(
        url=f"{OPENAI_HOST}/v1/audio/speech",
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": TTS_MODEL,
            "input": text,
            "voice": voice,
            "instructions": instructions,
            "response_format": "mp3",
        },
        timeout=120,
    )
    if response.status_code != 200:
        raise Exception(f"HTTP {response.status_code}: {response.text}")

    output_path.write_bytes(response.content)
    print(f"Saved speech to {output_path}")
    return output_path


if __name__ == "__main__":
    synthesize_speech(voice=Voice.coral)
    synthesize_speech(voice=Voice.nova, output_path=TASK_DIR / "speech_nova.mp3")

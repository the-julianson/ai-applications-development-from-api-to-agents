import base64
from pathlib import Path

import requests

from commons.constants import OPENAI_API_KEY, OPENAI_HOST

# https://developers.openai.com/api/docs/guides/audio#add-audio-to-your-existing-application

TASK_DIR = Path(__file__).resolve().parent
QUESTION_PATH = TASK_DIR / "question.mp3"
OUTPUT_PATH = TASK_DIR / "answer.mp3"
# The course README names gpt-4o-audio-preview. That model ID is no longer
# available on this API, so the current audio chat model is used instead.
AUDIO_MODEL = "gpt-audio"


def encode_audio(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def answer_audio_question(
    question_path: Path = QUESTION_PATH,
    output_path: Path = OUTPUT_PATH,
) -> dict:
    response = requests.post(
        url=f"{OPENAI_HOST}/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENAI_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": AUDIO_MODEL,
            "modalities": ["text", "audio"],
            "audio": {"voice": "ballad", "format": "mp3"},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Please respond to this voice message.",
                        },
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": encode_audio(question_path),
                                "format": "mp3",
                            },
                        },
                    ],
                }
            ],
        },
        timeout=180,
    )
    if response.status_code != 200:
        raise Exception(f"HTTP {response.status_code}: {response.text}")

    audio = response.json()["choices"][0]["message"]["audio"]
    output_path.write_bytes(base64.b64decode(audio["data"]))
    print(f"Transcript: {audio.get('transcript', '')}")
    print(f"Saved spoken answer to {output_path}")
    return audio


if __name__ == "__main__":
    answer_audio_question()

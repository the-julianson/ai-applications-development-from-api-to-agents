import base64
from pathlib import Path

import requests

from commons.constants import OPENAI_API_KEY, OPENAI_HOST

# https://developers.openai.com/api/reference/resources/images/methods/edit

TASK_DIR = Path(__file__).resolve().parent
LOGO_PATH = TASK_DIR / "logo.png"
OUTPUT_PATH = TASK_DIR / "logo_magic.png"
IMAGE_MODEL = "gpt-image-2"
EDIT_PROMPT = "Add magical sparkles, a soft glow, and a mystical aura around the logo."


def edit_image(output_path: Path = OUTPUT_PATH) -> Path:
    with LOGO_PATH.open("rb") as image_file:
        response = requests.post(
            url=f"{OPENAI_HOST}/v1/images/edits",
            headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
            data={"model": IMAGE_MODEL, "prompt": EDIT_PROMPT},
            files={"image": ("logo.png", image_file, "image/png")},
            timeout=180,
        )
    if response.status_code != 200:
        raise Exception(f"HTTP {response.status_code}: {response.text}")

    image_b64 = response.json()["data"][0]["b64_json"]
    output_path.write_bytes(base64.b64decode(image_b64))
    print(f"Saved edited image to {output_path}")
    return output_path


if __name__ == "__main__":
    edit_image()

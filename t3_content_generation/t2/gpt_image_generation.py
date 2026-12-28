import base64
from pathlib import Path

from commons.constants import OPENAI_HOST
from t3_content_generation._openai_client import OpenAIClientT3

# https://developers.openai.com/api/reference/resources/images/methods/generate

TASK_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = TASK_DIR / "smiling_catdog.png"
IMAGE_MODEL = "gpt-image-2"
IMAGE_PROMPT = "Smiling catdog"


def generate_image(output_path: Path = OUTPUT_PATH) -> Path:
    client = OpenAIClientT3(f"{OPENAI_HOST}/v1/images/generations")
    response = client.call(
        print_request=True,
        print_response=False,
        model=IMAGE_MODEL,
        prompt=IMAGE_PROMPT,
    )
    image_b64 = response["data"][0]["b64_json"]
    output_path.write_bytes(base64.b64decode(image_b64))
    print(f"Saved generated image to {output_path}")
    return output_path


if __name__ == "__main__":
    generate_image()

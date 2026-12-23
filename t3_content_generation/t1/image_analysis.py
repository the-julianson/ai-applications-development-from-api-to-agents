import base64
from pathlib import Path

from commons.constants import OPENAI_CHAT_COMPLETIONS_ENDPOINT, OPENAI_TERRA_MODEL
from t3_content_generation._openai_client import OpenAIClientT3

# https://developers.openai.com/api/docs/guides/images-vision?format=url&lang=curl
# https://developers.openai.com/api/docs/guides/images-vision?format=base64-encoded

TASK_DIR = Path(__file__).resolve().parent
LOGO_PATH = TASK_DIR / "logo.png"
ELEPHANT_URL = "https://a-z-animals.com/media/2019/11/Elephant-male-1024x535.jpg"
POEM_PROMPT = "Generate poem based on images"


def encode_image(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def analyze_images(print_request: bool = True, print_response: bool = True) -> str:
    logo_b64 = encode_image(LOGO_PATH)
    client = OpenAIClientT3(OPENAI_CHAT_COMPLETIONS_ENDPOINT)
    response = client.call(
        print_request=print_request,
        print_response=print_response,
        model=OPENAI_TERRA_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": POEM_PROMPT},
                    {"type": "image_url", "image_url": {"url": ELEPHANT_URL}},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{logo_b64}"},
                    },
                ],
            }
        ],
    )
    return response["choices"][0]["message"]["content"]


if __name__ == "__main__":
    print(analyze_images())

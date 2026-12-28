import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class CustomGeminiAIClient(AIClient):
    """
    Custom HTTP client for Google Gemini API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with Gemini's API directly
    and handle its Server-Sent Events (SSE) streaming format.
    """

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _build_contents(self, messages: list[Message]) -> list[dict]:
        contents: list[dict] = []
        for message in messages:
            role = "model" if message.role == Role.ASSISTANT else message.role.value
            contents.append(
                {
                    "role": role,
                    "parts": [{"text": message.content}],
                }
            )
        return contents

    def _request_body(self, messages: list[Message], kwargs: dict) -> dict:
        return {
            "system_instruction": {
                "parts": [{"text": self._system_prompt}],
            },
            "contents": self._build_contents(messages),
            "generationConfig": {
                "maxOutputTokens": kwargs.get("max_tokens", 1024),
            },
        }

    def _extract_text(self, data: dict) -> str:
        parts: list[str] = []
        for candidate in data.get("candidates", []):
            for part in candidate.get("content", {}).get("parts", []):
                if part.get("text"):
                    parts.append(part["text"])
        return "".join(parts)

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no candidates.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            The URL is constructed by appending ':generateContent' to the model endpoint.
            Uses 'x-goog-api-key' header for authentication.
            Response candidates contain content parts that are concatenated.
        """
        response = requests.post(
            url=f"{self._endpoint}/{self._model_name}:generateContent",
            headers=self._headers(),
            json=self._request_body(messages, kwargs),
        )
        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        data = response.json()
        if not data.get("candidates"):
            raise ValueError("No candidates have been present in the response")

        content = self._extract_text(data)
        print(content)
        return Message(role=Role.ASSISTANT, content=content)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed using Gemini's SSE format, with text chunks
        printed immediately as they arrive.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The complete AI response message after all chunks are received.

        Note:
            The URL is constructed with ':streamGenerateContent?alt=sse' endpoint.
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
            Each SSE chunk contains candidates with content parts.
            Each text chunk is printed to stdout as it arrives.
        """
        parts: list[str] = []
        async with aiohttp.ClientSession() as session:
            async with session.post(
                url=f"{self._endpoint}/{self._model_name}:streamGenerateContent?alt=sse",
                headers=self._headers(),
                json=self._request_body(messages, kwargs),
            ) as response:
                if response.status != 200:
                    raise Exception(f"HTTP {response.status}: {await response.text()}")

                async for raw_line in response.content:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue

                    payload = json.loads(line[len("data: ") :])
                    text = self._extract_text(payload)
                    if text:
                        print(text, end="", flush=True)
                        parts.append(text)

        print()
        return Message(role=Role.ASSISTANT, content="".join(parts))

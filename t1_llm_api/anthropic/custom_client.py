import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.base_client import AIClient


class CustomAnthropicAIClient(AIClient):
    """
    Custom HTTP client for Anthropic's Claude API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with Claude's API directly
    and handle its Server-Sent Events (SSE) streaming format.
    """

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self._api_key,
            "anthropic-version": "2026-10-21",
            "Content-Type": "application/json",
        }

    def _build_messages(self, messages: list[Message]) -> list[dict]:
        return [message.to_dict() for message in messages]

    def _max_tokens(self, kwargs: dict) -> int:
        return kwargs.get("max_tokens", 1024)

    def _request_body(
        self, messages: list[Message], stream: bool, kwargs: dict
    ) -> dict:
        body = {
            "model": self._model_name,
            "max_tokens": self._max_tokens(kwargs),
            "system": self._system_prompt,
            "messages": self._build_messages(messages),
        }
        if stream:
            body["stream"] = True
        return body

    def _extract_text(self, data: dict) -> str:
        parts: list[str] = []
        for block in data.get("content", []):
            if block.get("type") == "text" and block.get("text"):
                parts.append(block["text"])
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
            ValueError: If the API response contains no content blocks.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            Requires 'x-api-key' header and 'anthropic-version' header.
            Claude's API returns content as an array of content blocks.
            The response is printed to stdout before being returned.
        """
        response = requests.post(
            url=self._endpoint,
            headers=self._headers(),
            json=self._request_body(messages, stream=False, kwargs=kwargs),
        )
        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        data = response.json()
        if not data.get("content"):
            raise ValueError("No content blocks have been present in the response")

        content = self._extract_text(data)
        print(content)
        return Message(role=Role.ASSISTANT, content=content)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with Server-Sent Events (SSE).

        The response is streamed using Anthropic's SSE format, with text deltas
        printed immediately as they arrive.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters like max_tokens (default: 1024).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses Server-Sent Events (SSE) format where each line starts with "data: ".
            Listens for 'content_block_delta' events with 'text_delta' type.
            Stops processing when 'message_stop' event is received.
            Each delta is printed to stdout as it arrives.
        """
        parts: list[str] = []
        current_event: str | None = None

        async with aiohttp.ClientSession() as session:
            async with session.post(
                url=self._endpoint,
                headers=self._headers(),
                json=self._request_body(messages, stream=True, kwargs=kwargs),
            ) as response:
                if response.status != 200:
                    raise Exception(f"HTTP {response.status}: {await response.text()}")

                while True:
                    raw_line = await response.content.readline()
                    if not raw_line:
                        break

                    line = raw_line.decode("utf-8").rstrip("\r\n")
                    if line.startswith("event: "):
                        current_event = line[len("event: ") :].strip()
                        continue
                    if not line.startswith("data: "):
                        if line == "":
                            current_event = None
                        continue

                    payload = json.loads(line[len("data: ") :])
                    event_type = current_event or payload.get("type")
                    if event_type == "message_stop":
                        break
                    if event_type != "content_block_delta":
                        continue

                    delta = payload.get("delta", {})
                    if delta.get("type") != "text_delta":
                        continue

                    text = delta.get("text")
                    if text:
                        print(text, end="", flush=True)
                        parts.append(text)

        print()
        return Message(role=Role.ASSISTANT, content="".join(parts))

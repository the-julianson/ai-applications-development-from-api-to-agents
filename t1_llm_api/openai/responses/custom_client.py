import json
import aiohttp
import requests

from commons.models.message import Message
from commons.models.role import Role
from t1_llm_api.openai.base import BaseOpenAIClient


class CustomOpenAIResponsesClient(BaseOpenAIClient):
    """
    Custom HTTP client for OpenAI Responses API.

    This implementation uses raw HTTP requests (requests/aiohttp) instead of
    the official SDK, demonstrating how to interact with the Responses API directly
    and handle its unique event-based streaming format.
    """

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": self._api_key,
            "Content-Type": "application/json",
        }

    def _build_input(self, messages: list[Message]) -> list[dict]:
        return [message.to_dict() for message in messages]

    def _extract_output_text(self, data: dict) -> str:
        if data.get("output_text"):
            return data["output_text"]

        parts: list[str] = []
        for item in data.get("output", []):
            if item.get("type") != "message":
                continue
            for content in item.get("content", []):
                if content.get("type") == "output_text" and content.get("text"):
                    parts.append(content["text"])
        return "".join(parts)

    def response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a synchronous response using raw HTTP POST request.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The AI's response message.

        Raises:
            ValueError: If the API response contains no output text.
            Exception: If the HTTP request fails (non-200 status code).

        Note:
            Uses the Responses API format with 'instructions' and 'input' parameters.
            The response is printed to stdout before being returned.
        """
        response = requests.post(
            url=self._endpoint,
            headers=self._headers(),
            json={
                "model": self._model_name,
                "instructions": self._system_prompt,
                "input": self._build_input(messages),
            },
        )
        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        content = self._extract_output_text(response.json())
        if not content:
            raise ValueError("No output text has been present in the response")

        print(content)
        return Message(role=Role.ASSISTANT, content=content)

    async def stream_response(self, messages: list[Message], **kwargs) -> Message:
        """
        Get a streaming response using raw HTTP with event-based streaming.

        The Responses API uses a different SSE format than Chat Completions,
        with explicit event types and data fields.

        Args:
            messages (list[Message]): The conversation history.
            **kwargs: Additional parameters for the API (currently unused).

        Returns:
            Message: The complete AI response message after all deltas are received.

        Note:
            Uses event-based Server-Sent Events (SSE) format.
            Listens for 'response.output_text.delta' events to build the response.
            Each line with "event: " specifies the event type, followed by "data: " with the payload.
        """
        parts: list[str] = []
        current_event: str | None = None

        async with aiohttp.ClientSession() as session:
            async with session.post(
                url=self._endpoint,
                headers=self._headers(),
                json={
                    "model": self._model_name,
                    "instructions": self._system_prompt,
                    "input": self._build_input(messages),
                    "stream": True,
                },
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

                    data = line[len("data: ") :]
                    if data == "[DONE]":
                        break

                    payload = json.loads(data)
                    event_type = current_event or payload.get("type")
                    if event_type != "response.output_text.delta":
                        continue

                    delta = payload.get("delta")
                    if delta:
                        print(delta, end="", flush=True)
                        parts.append(delta)

        print()
        return Message(role=Role.ASSISTANT, content="".join(parts))

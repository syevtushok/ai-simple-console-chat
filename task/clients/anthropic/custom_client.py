import json

import aiohttp
import requests

from task.clients.base import AIClient
from task.models.message import Message
from task.models.role import Role


class CustomAnthropicAIClient(AIClient):

    def get_completion(self, messages: list[Message], **kwargs) -> Message:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"}

        body = {
            "model": self._model_name,
            "max_tokens": 1024,
            "system": self._system_prompt,
            "stream": False,
            "messages": [
                *[msg.to_dict() for msg in messages]
            ]
        }

        response = requests.post(url=self._endpoint, headers=headers, json=body)
        response_json = response.json()

        return Message(role=Role.AI, content=response_json["content"][0]["text"] or "")

    async def stream_completion(self, messages: list[Message], **kwargs) -> Message:
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"}

        body = {
            "model": self._model_name,
            "max_tokens": 1024,
            "system": self._system_prompt,
            "stream": True,
            "messages": [
                *[msg.to_dict() for msg in messages]
            ]
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(url=self._endpoint, headers=headers, json=body) as resp:
                result = ""
                async for line in resp.content:
                    decoded_line = line.decode('utf-8').strip()
                    if decoded_line.startswith("data: "):
                        data_str = decoded_line[len("data: "):]
                        if data_str == "[DONE]":
                            break
                        try:
                            data_json = json.loads(data_str)
                            if data_json.get("type") == "content_block_delta":
                                chunk_message = data_json.get("delta", {}).get("text", "") or ""
                                result += chunk_message
                        except json.JSONDecodeError as e:
                            print("Failed to decode JSON:", e)

                return Message(role=Role.AI, content=result)

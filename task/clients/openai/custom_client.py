import json

import aiohttp
import requests

from task.clients.openai.base import BaseOpenAIClient
from task.models.message import Message
from task.models.role import Role


class CustomOpenAIClient(BaseOpenAIClient):

    def get_completion(self, messages: list[Message], **kwargs) -> Message:
        post = requests.post(url=self._endpoint,
                             headers={"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"},
                             json={"model": self._model_name,
                                   "messages": [{"role": Role.SYSTEM.value, "content": self._system_prompt},
                                                *[msg.to_dict() for msg in messages]]})
        return Message(role=Role.AI, content=post.json().get("choices")[0].get("message").get("content"))

    async def stream_completion(self, messages: list[Message], **kwargs) -> Message:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self._api_key}"}
        body = {"model": self._model_name,
                "messages": [{"role": Role.SYSTEM.value, "content": self._system_prompt},
                             *[msg.to_dict() for msg in messages]], "stream": True}

        result = ""
        async with aiohttp.ClientSession() as session:
            async with session.post(url=self._endpoint,
                                    headers=headers,
                                    json=body) as resp:
                if resp.status != 200:
                    error_message = await resp.text()
                    print(f"Error: {resp.status}, Message: {error_message}")
                else:
                    async for line in resp.content:
                        if line:
                            decoded_line = line.decode('utf-8').strip()
                            if decoded_line.startswith("data: "):
                                data = decoded_line[6:]
                                if data == "[DONE]":
                                    break
                                try:
                                    json_data = json.loads(data)
                                    chunk_message = json_data.get("choices")[0].get("delta", {}).get("content", "")
                                    result += chunk_message
                                except json.JSONDecodeError:
                                    continue

        return Message(role=Role.AI, content=result)

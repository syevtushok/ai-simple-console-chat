from openai import OpenAI, AsyncOpenAI

from task.clients.openai.base import BaseOpenAIClient
from task.models.message import Message
from task.models.role import Role


class OpenAIClient(BaseOpenAIClient):

    def __init__(self, endpoint: str, model_name: str, system_prompt: str, api_key: str):
        super().__init__(endpoint=endpoint, model_name=model_name, system_prompt=system_prompt, api_key=api_key)
        self._openai_client = OpenAI(api_key=api_key)
        self._async_openai_client = AsyncOpenAI(api_key=api_key)

    def get_completion(self, messages: list[Message], **kwargs) -> Message:
        message_history = [{"role": Role.SYSTEM.value, "content": self._system_prompt},
                           *[msg.to_dict() for msg in messages]]

        response = self._openai_client.chat.completions.create(
            model=self._model_name,
            messages=message_history,
            **kwargs)
        return Message(role=Role.AI, content=response.choices[0].message.content)

    async def stream_completion(self, messages: list[Message], **kwargs) -> Message:
        message_history = [{"role": Role.SYSTEM.value, "content": self._system_prompt},
                           *[msg.to_dict() for msg in messages]]

        result = ""
        response_stream = await self._async_openai_client.chat.completions.create(model=self._model_name,
                                                                                  messages=message_history,
                                                                                  stream=True,
                                                                                  **kwargs)

        async for chunk in response_stream:
            chunk_message = chunk.choices[0].delta.content or ""
            result += chunk_message

        return Message(role=Role.AI, content=result)

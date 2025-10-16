from anthropic import Anthropic, AsyncAnthropic

from task.clients.base import AIClient
from task.models.message import Message
from task.models.role import Role


class AnthropicAIClient(AIClient):

    def __init__(self, endpoint: str, model_name: str, api_key: str, system_prompt: str):
        super().__init__(endpoint=endpoint, model_name=model_name, api_key=api_key, system_prompt=system_prompt)
        self._anthropic_client = Anthropic(api_key=api_key)
        self._async_anthropic_client = AsyncAnthropic(api_key=api_key)

    def get_completion(self, messages: list[Message], **kwargs) -> Message:
        response = self._anthropic_client.messages.create(system=self._system_prompt,
                                                          model=self._model_name,
                                                          max_tokens=1024,
                                                          messages=[
                                                              {"role": Role.USER.value, "content": self._system_prompt},
                                                              *[msg.to_dict() for msg in messages]])

        result = response.content[0].text or ""

        return Message(role=Role.AI, content=result)

    async def stream_completion(self, messages: list[Message], **kwargs) -> Message:
        result = ""
        stream = await self._async_anthropic_client.messages.create(
            system=self._system_prompt,
            model=self._model_name,
            max_tokens=1024,
            messages=[
                {"role": Role.USER.value, "content": self._system_prompt}, *[msg.to_dict() for msg in messages],
            ],
            stream=True
        )

        async for event in stream:
            if event.type == "content_block_delta":
                chunk_message = event.delta.text or ""
                result += chunk_message

        return Message(role=Role.AI, content=result)

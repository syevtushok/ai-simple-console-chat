import asyncio

from task.clients.anthropic.client import AnthropicAIClient
from task.clients.anthropic.custom_client import CustomAnthropicAIClient
from task.clients.base import AIClient
from task.clients.openai.client import OpenAIClient
from task.clients.openai.custom_client import CustomOpenAIClient
from task.constants import DEFAULT_SYSTEM_PROMPT, OPENAI_ENDPOINT, ANTHROPIC_API_KEY, ANTHROPIC_ENDPOINT, OPENAI_API_KEY
from task.models.conversation import Conversation
from task.models.message import Message
from task.models.role import Role


async def start(stream: bool, client: AIClient) -> None:
    conversation = Conversation()
    while True:
        user_input = input("You: ")
        if user_input.lower() in {"exit", "quit"}:
            print("Exiting the chat. Goodbye!")
            break

        user_message = Message(role=Role.USER, content=user_input)
        conversation.add_message(user_message)

        if stream:
            ai_message = await client.stream_completion(conversation.get_messages())
        else:
            ai_message = client.get_completion(conversation.get_messages())

        conversation.add_message(ai_message)
        print(f"AI: {ai_message.content}")


openai_client = OpenAIClient(endpoint=OPENAI_ENDPOINT, model_name="gpt-3.5-turbo", system_prompt=DEFAULT_SYSTEM_PROMPT,
                             api_key=OPENAI_API_KEY)
custom_openai_client = CustomOpenAIClient(endpoint=OPENAI_ENDPOINT, model_name="gpt-3.5-turbo",
                                          system_prompt=DEFAULT_SYSTEM_PROMPT,
                                          api_key=OPENAI_API_KEY)
anthropic_client = AnthropicAIClient(endpoint=ANTHROPIC_ENDPOINT, api_key=ANTHROPIC_API_KEY,
                                     model_name="claude-sonnet-4-5-20250929", system_prompt=DEFAULT_SYSTEM_PROMPT)
custom_anthropic_client = CustomAnthropicAIClient(endpoint=ANTHROPIC_ENDPOINT, api_key=ANTHROPIC_API_KEY,
                                                  model_name="claude-sonnet-4-5-20250929",
                                                  system_prompt=DEFAULT_SYSTEM_PROMPT)

# asyncio.run(start(stream=False, client=openai_client))
# asyncio.run(start(stream=True, client=openai_client))
# asyncio.run(start(stream=False, client=custom_openai_client))
# asyncio.run(start(stream=True, client=custom_openai_client))
# asyncio.run(start(stream=False, client=anthropic_client))
asyncio.run(start(stream=True, client=anthropic_client))
# asyncio.run(start(stream=False, client=custom_anthropic_client))
# asyncio.run(start(stream=True, client=custom_anthropic_client))

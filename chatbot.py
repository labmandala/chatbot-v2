import logging

import tiktoken
from openai import OpenAI

# 1. Include clean YYYY-MM-DD HH:MM:SS timestamps for reporting
logging.basicConfig(
    filename="chat_tokens.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logging.getLogger("httpx").setLevel(logging.WARNING)

client = OpenAI()

def get_api_chat_response_message(model, messages):
    api_response = client.chat.completions.create(
        model=model,
        messages=messages
    )
    response_content = api_response.choices[0].message.content
    return response_content, api_response.usage

model = "gpt-6-luna"

try:
    encoding = tiktoken.encoding_for_model(model)
except KeyError:
    encoding = tiktoken.get_encoding("o200k_base")

token_input_limit = 12289
chat_history = []
user_input = ""

# 2. Track turn number alongside session totals
turn_count = 0
session_prompt_tokens = 0
session_completion_tokens = 0
session_total_tokens = 0

while True:
    if user_input == "":
        user_input = input("Chatbot: Hello there, I'm your helpful chatbot! Type exit to end our chat. What's your name? ")
        user_name = f"User name is {user_input}"
        chat_history.append({
            "role": "user",
            "content": user_name
        })
    else:
        user_input = input("You: ")

    if user_input.lower() == "exit":
        # 3. Log final session summary (date is automatically prepended by %(asctime)s)
        logging.info(
            f"SESSION TOTAL | Turns: {turn_count} | "
            f"Prompt: {session_prompt_tokens} | "
            f"Completion: {session_completion_tokens} | "
            f"Total: {session_total_tokens}"
        )
        break

    token_count = len(encoding.encode(user_input))

    if token_count > token_input_limit:
        print("Your prompt is too long. Please try again.")
        continue

    chat_history.append({
        "role": "user",
        "content": user_input
    })

    response, usage = get_api_chat_response_message(model, chat_history)

    turn_count += 1
    session_prompt_tokens += usage.prompt_tokens
    session_completion_tokens += usage.completion_tokens
    session_total_tokens += usage.total_tokens

    # 4. Log individual turn usage
    logging.info(
        f"TURN {turn_count} | "
        f"Prompt: {usage.prompt_tokens} | "
        f"Completion: {usage.completion_tokens} | "
        f"Total: {usage.total_tokens}"
    )

    print("Chatbot: ", response)

    chat_history.append({
        "role": "assistant",
        "content": response
    })

import logging

import tiktoken
from openai import OpenAI

# 1. Configure logging and silence httpx noise
logging.basicConfig(
    filename="chat_tokens.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logging.getLogger("httpx").setLevel(logging.WARNING)

client = OpenAI()

def get_api_chat_response_message(model, messages):
    api_response = client.chat.completions.create(
        model=model,
        messages=messages
    )

    response_content = api_response.choices[0].message.content
    
    # 2. Return both the text and the usage object
    # Return tuple from function, so main loop can access the API's exact token counts
    return response_content, api_response.usage

model = "gpt-6-luna"

try:
    encoding = tiktoken.encoding_for_model(model)
except KeyError:
    encoding = tiktoken.get_encoding("o200k_base")

token_input_limit = 12289
chat_history = []
user_input = ""

# 3. Initialize session counters before the loop
# Also use += after each API call below to accumulate them
session_prompt_tokens = 0
session_completion_tokens = 0
session_total_tokens = 0

while True:
    if (user_input == ""):
        user_input = input("Chatbot: Hello there, I'm your helpful chatbot! Type exit to end our chat. What's your name? ")
        user_name = f"User name is {user_input}"
        chat_history.append({
            "role": "user",
            "content": user_name
        })
    else:
        user_input = input("You: ")
        
    if user_input.lower() == "exit":
        # 4. Log the final session totals right before exiting
        logging.info(
            f"Session ended - Prompt: {session_prompt_tokens}, "
            f"Completion: {session_completion_tokens}, "
            f"Total: {session_total_tokens}"
        )
        # Replaced exit with break so the script cleanly exits the loop and flushes the log file
        break

    token_count = len(encoding.encode(user_input))

    if token_count > token_input_limit:
        print("Your prompt is too long. Please try again.")
        continue

    chat_history.append({
        "role": "user",
        "content": user_input
    })

    # 5. Unpack both returned values and add to your running totals
    response, usage = get_api_chat_response_message(model, chat_history)
    
    session_prompt_tokens += usage.prompt_tokens
    session_completion_tokens += usage.completion_tokens
    session_total_tokens += usage.total_tokens

    print("Chatbot: ", response)

    chat_history.append({
        "role": "assistant",
        "content": response
    })

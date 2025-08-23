from ollama import chat

# Ask for input
prompt = input("Ask me anything: ")

# Define the model, prompt, and stream
stream = chat(
    model="gemma3:4b", # Can change model name here
    messages=[{"role": "user", "content": prompt}],
    stream=True,
)

# Stream the response
for chunk in stream:
    print(chunk["message"]["content"], end="", flush=True)

from ollama import chat

# Ask for input
prompt = input("Ask me anything: ")

# Define the model, prompt, and stream
try:
    stream = chat(
        model="gemma3:4b", # Can change model name here
        messages=[{"role": "user", "content": prompt}],
        stream=True,
    )
except Exception as e:
    print(f"Connection error: {e}")
    exit(1)

# Stream the response
for chunk in stream:
    print(chunk["message"]["content"], end="", flush=True)

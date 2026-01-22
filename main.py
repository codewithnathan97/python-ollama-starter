import requests
import json

# Ollama chat API URL
url = "http://localhost:11434/api/chat"


def call_ollama(prompt: str):
    # Define the payload: model, prompt
    payload = {
        "model": "gemma3:4b",  # Can change model name here
        "messages": [{"role": "user", "content": prompt}],
    }

    # Send request
    with requests.post(url, json=payload, stream=True, timeout=60) as r:
        r.raise_for_status()
        if r.status_code != 200:
            print(f"Error: {r.status_code}")
            print(r.text)

        for line in r.iter_lines():
            if not line:
                continue
            try:
                # Parse each line as a JSON object
                data = json.loads(line.decode("utf-8"))
                # Check and print data['message']['content']
                if "message" in data and "content" in data["message"]:
                    print(data["message"]["content"], end="")
            except json.JSONDecodeError:
                print(f"\nFailed to parse line: {line}")
    print()  # newline after stream ends


# Ask for input and call Ollama
prompt = input("Ask me anything: ")
call_ollama(prompt)

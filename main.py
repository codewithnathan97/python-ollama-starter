"""
Ollama Chat API Client

A command-line interface for interacting with Ollama's chat API.
Supports streaming responses from local AI models.
"""

import argparse
import json
import os
import sys
from typing import Optional

import requests


def get_ollama_host() -> str:
    """Get the Ollama API host from environment variable or use default.
    
    Returns:
        str: The Ollama API host URL.
    """
    return os.getenv("OLLAMA_HOST", "http://localhost:11434")


def get_default_model() -> str:
    """Get the default model name from environment variable or use default.
    
    Returns:
        str: The default model name.
    """
    return os.getenv("OLLAMA_MODEL", "gemma3:4b")


def validate_prompt(prompt: str) -> bool:
    """Validate that the prompt is not empty.
    
    Args:
        prompt: The user input prompt.
    
    Returns:
        bool: True if prompt is valid, False otherwise.
    """
    return bool(prompt and prompt.strip())


def call_ollama(prompt: str, model: Optional[str] = None, host: Optional[str] = None) -> bool:
    """Send a prompt to the Ollama chat API and stream the response.
    
    Args:
        prompt: The user input prompt to send to the model.
        model: The model name to use. Defaults to environment variable or 'gemma3:4b'.
        host: The Ollama API host URL. Defaults to environment variable or localhost.
    
    Returns:
        bool: True if the request was successful, False otherwise.
    
    Raises:
        requests.exceptions.ConnectionError: If unable to connect to the Ollama server.
        requests.exceptions.Timeout: If the request times out.
        requests.exceptions.RequestException: For other request-related errors.
    """
    if not validate_prompt(prompt):
        print("Error: Prompt cannot be empty. Please enter a valid question.")
        return False
    
    # Use provided values or fall back to defaults/environment variables
    model_name = model or get_default_model()
    ollama_host = host or get_ollama_host()
    
    # Construct the API URL
    url = f"{ollama_host}/api/chat"
    
    # Define the payload
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
    }
    
    try:
        # Send request with streaming
        with requests.post(url, json=payload, stream=True, timeout=60) as response:
            if response.status_code != 200:
                print(f"Error: Received non-200 response ({response.status_code})")
                print(f"Response: {response.text}")
                return False
            
            # Stream and parse the response
            for line in response.iter_lines():
                if not line:
                    continue
                try:
                    # Parse each line as a JSON object
                    data = json.loads(line.decode("utf-8"))
                    # Check and print the message content
                    if "message" in data and "content" in data["message"]:
                        print(data["message"]["content"], end="", flush=True)
                except json.JSONDecodeError:
                    print(f"\nWarning: Failed to parse line: {line}")
                except UnicodeDecodeError:
                    print(f"\nWarning: Failed to decode line: {line}")
            print()  # Newline after stream ends
            return True
            
    except requests.exceptions.ConnectionError as e:
        print(f"Error: Unable to connect to Ollama server at {ollama_host}")
        print("Make sure Ollama is running with: ollama serve")
        print(f"Details: {e}")
        return False
    except requests.exceptions.Timeout as e:
        print(f"Error: Request timed out. The model may be taking too long to respond.")
        print(f"Details: {e}")
        return False
    except requests.exceptions.RequestException as e:
        print(f"Error: Request failed - {e}")
        return False
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return False


def main() -> int:
    """Main entry point for the Ollama chat CLI.
    
    Returns:
        int: Exit code (0 for success, 1 for error).
    """
    parser = argparse.ArgumentParser(
        description="Chat with local AI models using Ollama",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "What is Python?"
  python main.py --model llama3 "Explain quantum computing"
  python main.py --host http://localhost:11434 "Hello, world!"
        """,
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="The prompt to send to the model",
    )
    parser.add_argument(
        "--model",
        "-m",
        default=None,
        help=f"Ollama model to use (default: {get_default_model()})",
    )
    parser.add_argument(
        "--host",
        "-H",
        default=None,
        help=f"Ollama API host URL (default: {get_ollama_host()})",
    )
    
    args = parser.parse_args()
    
    # If no prompt provided via args, ask for input
    if args.prompt is None:
        try:
            prompt = input("Ask me anything: ")
        except (EOFError, KeyboardInterrupt):
            print("\nNo input received.")
            return 1
    else:
        prompt = args.prompt
    
    success = call_ollama(prompt, model=args.model, host=args.host)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

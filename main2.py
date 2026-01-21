"""
Ollama Chat Client using the official ollama library

A command-line interface for interacting with Ollama's chat API.
Supports streaming responses from local AI models.
"""

import argparse
import os
import sys
from typing import Generator, Optional

from ollama import chat, ChatResponse
from ollama import Client as OllamaClient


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


def stream_chat(
    prompt: str,
    model: Optional[str] = None,
    host: Optional[str] = None,
) -> bool:
    """Send a prompt to the Ollama chat API and stream the response.
    
    Args:
        prompt: The user input prompt to send to the model.
        model: The model name to use. Defaults to environment variable or 'gemma3:4b'.
        host: The Ollama API host URL. Defaults to environment variable or localhost.
    
    Returns:
        bool: True if the request was successful, False otherwise.
    
    Raises:
        ollama.ResponseError: If the API returns an error response.
        ollama.RequestError: If there's a network or request error.
        ConnectionError: If unable to connect to the Ollama server.
    """
    if not validate_prompt(prompt):
        print("Error: Prompt cannot be empty. Please enter a valid question.")
        return False
    
    # Use provided values or fall back to defaults/environment variables
    model_name = model or get_default_model()
    ollama_host = host or get_ollama_host()
    
    try:
        # Configure the client with the host
        client = OllamaClient(host=ollama_host)
        
        # Stream the response
        stream: Generator[ChatResponse] = client.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        )
        
        # Stream and print the response chunks
        for chunk in stream:
            if "message" in chunk and "content" in chunk["message"]:
                print(chunk["message"]["content"], end="", flush=True)
        print()  # Newline after stream ends
        return True
        
    except Exception as e:
        error_type = type(e).__name__
        print(f"Error ({error_type}): {e}")
        
        # Provide helpful error messages based on error type
        if "ConnectionError" in error_type or "Connect" in str(e):
            print(f"Make sure Ollama is running at {ollama_host}")
            print("Start Ollama with: ollama serve")
        elif "ResponseError" in error_type:
            print("The model may not be available. Pull it with: ollama pull <model_name>")
        elif "model" in str(e).lower():
            print(f"The model '{model_name}' may not be available.")
            print(f"Available models: ollama list")
            print(f"Pull a model: ollama pull {model_name}")
        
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
  python main2.py "What is Python?"
  python main2.py --model llama3 "Explain quantum computing"
  python main2.py --host http://localhost:11434 "Hello, world!"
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
    
    success = stream_chat(prompt, model=args.model, host=args.host)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

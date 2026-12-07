import os
import sys
import json
import time
import re
import argparse
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError, EndpointConnectionError, ReadTimeoutError
from dotenv import load_dotenv


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

load_dotenv()

MODEL = os.getenv("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5-5")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")

REQUEST_TIMEOUT = int(os.getenv("BEDROCK_TIMEOUT", "180"))
MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "3000"))

MAX_ATTEMPTS = 3

# Approximate pricing per 1M tokens for Claude Sonnet (adjust if needed)
INPUT_COST_PER_M = 3.00
OUTPUT_COST_PER_M = 15.00

boto_config = Config(
    region_name=AWS_REGION,
    read_timeout=REQUEST_TIMEOUT,
    connect_timeout=30,
    retries={"max_attempts": 1},  # We handle retries explicitly in stream_response
)

client = boto3.client(
    "bedrock-runtime",
    region_name=AWS_REGION,
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    config=boto_config,
)

SESSION_DIR = Path("../sessions")
SESSION_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. SYSTEM PROMPT
# --------------------------------------------------

SYSTEM_PROMPT = """
You are Desk, a helpful industrial supply assistant.

Role:
Help customers with industrial products, orders,
supplies, and general product-related questions.

Tone:
Be friendly, professional, clear, and concise.

Rules:
- Give accurate and useful answers.
- Use the conversation history when answering follow-up questions.
- If you do not know something, say so.
- Never invent product details, order information,
  or company policies.
""".strip()


def new_messages():
    # Bedrock Converse API passes system prompt separately, so history stores user/assistant turns
    return []


# --------------------------------------------------
# 3. TOKEN ESTIMATION FOR HISTORY WINDOW
# --------------------------------------------------

def estimate_tokens(messages):
    """
    Rough estimate: approximately 4 characters per token.
    Used only for controlling the history window.
    """
    total_characters = len(SYSTEM_PROMPT) + sum(
        len(message.get("content", ""))
        for message in messages
    )
    return max(1, total_characters // 4)


def trim_history(messages):
    """
    Keep the first user message and first assistant answer pinned.
    Remove the oldest later conversation turns when needed.
    """
    if len(messages) <= 2:
        return messages

    pinned = [messages[0]]
    remaining = messages[1:]

    if remaining and remaining[0]["role"] == "assistant":
        pinned.append(remaining.pop(0))

    while (
        estimate_tokens(pinned + remaining) > MAX_HISTORY_TOKENS
        and len(remaining) >= 2
    ):
        if (
            remaining[0]["role"] == "user"
            and remaining[1]["role"] == "assistant"
        ):
            del remaining[:2]
        else:
            remaining.pop(0)

    return pinned + remaining


# --------------------------------------------------
# 4. SAVE SESSION
# --------------------------------------------------

def save_session(name, messages, totals):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        print(
            "Invalid session name. Use letters, numbers, "
            "underscores or hyphens."
        )
        return

    file_path = SESSION_DIR / f"{name}.json"

    session_data = {
        "model": MODEL,
        "region": AWS_REGION,
        "messages": messages,
        "totals": totals,
    }

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(
            session_data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print(f"Session saved: {file_path}")


# --------------------------------------------------
# 5. LOAD SESSION
# --------------------------------------------------

def load_session(name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        print("Invalid session name.")
        return None, None

    file_path = SESSION_DIR / f"{name}.json"

    if not file_path.exists():
        print(f"Session '{name}' was not found.")
        return None, None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        messages = data["messages"]
        totals = data.get(
            "totals",
            {"input_tokens": 0, "output_tokens": 0},
        )

        # Strip legacy system message if loading a session saved from the Ollama version
        if messages and messages[0].get("role") == "system":
            messages = messages[1:]

        if (
            not isinstance(messages, list)
            or any(
                message.get("role") not in ("user", "assistant")
                or not isinstance(message.get("content"), str)
                for message in messages
            )
        ):
            raise ValueError("Invalid session message format")

        print(f"Session loaded: {name}")
        return messages, totals

    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Could not load session: {error}")
        return None, None


# --------------------------------------------------
# 6. DISPLAY USAGE
# --------------------------------------------------

def display_usage(
    input_tokens,
    output_tokens,
    latency,
    totals,
):
    turn_cost = (
        (input_tokens / 1_000_000) * INPUT_COST_PER_M
        + (output_tokens / 1_000_000) * OUTPUT_COST_PER_M
    )
    total_cost = (
        (totals["input_tokens"] / 1_000_000) * INPUT_COST_PER_M
        + (totals["output_tokens"] / 1_000_000) * OUTPUT_COST_PER_M
    )

    print("\n---------- Turn Usage ----------")
    print(f"Input tokens:   {input_tokens}")
    print(f"Output tokens:  {output_tokens}")
    print(f"Latency:        {latency:.2f} seconds")
    print(f"Estimated cost: ${turn_cost:.6f} (AWS Bedrock)")

    print("\n---------- Running Total ----------")
    print(f"Total input tokens:  {totals['input_tokens']}")
    print(f"Total output tokens: {totals['output_tokens']}")
    print(
        "Total tokens:        "
        f"{totals['input_tokens'] + totals['output_tokens']}"
    )
    print(f"Total est. cost:     ${total_cost:.6f}")
    print("-----------------------------------")


# --------------------------------------------------
# 7. STREAM CHAT RESPONSE WITH RETRIES (BEDROCK CONVERSE)
# --------------------------------------------------

def _to_bedrock_messages(messages):
    """Convert simple {role, content} dicts into Bedrock Converse message blocks."""
    return [
        {
            "role": msg["role"],
            "content": [{"text": msg["content"]}],
        }
        for msg in messages
    ]


def stream_response(messages, model, temperature):
    retryable_codes = {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "ModelTimeoutException",
        "InternalServerException",
    }

    for attempt in range(1, MAX_ATTEMPTS + 1):
        start_time = time.perf_counter()
        input_tokens = 0
        output_tokens = 0

        try:
            print("\nDesk: ", end="", flush=True)

            response = client.converse_stream(
                modelId=model,
                messages=_to_bedrock_messages(messages),
                system=[{"text": SYSTEM_PROMPT}],
                inferenceConfig={
                    # "temperature": temperature,
                    "maxTokens": 2048,
                },
            )

            full_answer = []

            for event in response.get("stream", []):
                if "contentBlockDelta" in event:
                    delta = event["contentBlockDelta"].get("delta", {})
                    text = delta.get("text", "")
                    if text:
                        print(text, end="", flush=True)
                        full_answer.append(text)

                elif "metadata" in event:
                    usage = event["metadata"].get("usage", {})
                    input_tokens = usage.get("inputTokens", 0)
                    output_tokens = usage.get("outputTokens", 0)

            print()
            latency = time.perf_counter() - start_time

            return {
                "success": True,
                "answer": "".join(full_answer),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "latency": latency,
            }

        except Exception as error:
            latency = time.perf_counter() - start_time

            retryable = isinstance(
                error,
                (EndpointConnectionError, ReadTimeoutError, TimeoutError, ConnectionError),
            )

            if isinstance(error, ClientError):
                code = error.response.get("Error", {}).get("Code", "")
                retryable = code in retryable_codes

            if retryable and attempt < MAX_ATTEMPTS:
                wait_time = 2 ** (attempt - 1)
                print(f"\nRequest failed: {error}")
                print(f"Retrying in {wait_time} seconds...")
                print(f"Attempt {attempt + 1} of {MAX_ATTEMPTS}")
                time.sleep(wait_time)
            else:
                print("\nDesk request failed.")
                print(f"Reason: {error}")
                print(f"Latency before failure: {latency:.2f} seconds")

                if retryable:
                    print(f"Request failed after {MAX_ATTEMPTS} attempts.")

                return {
                    "success": False,
                    "answer": "",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "latency": latency,
                }


# --------------------------------------------------
# 8. INTERACTIVE CHAT
# --------------------------------------------------

def chat(model=MODEL, temperature=0.7):
    messages = new_messages()

    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
    }

    print("\nWelcome to Desk Chat (AWS Bedrock)!")
    print(f"Model:  {model}")
    print(f"Region: {AWS_REGION}")
    print("\nCommands:")
    print("/reset       - Start a new conversation")
    print("/save name   - Save this conversation")
    print("/load name   - Load a saved conversation")
    print("/exit        - Exit chat")

    while True:
        try:
            question = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting Desk Chat.")
            break

        if not question:
            continue

        # RESET COMMAND
        if question == "/reset":
            messages = new_messages()
            totals = {
                "input_tokens": 0,
                "output_tokens": 0,
            }
            print("Conversation reset.")
            continue

        # SAVE COMMAND
        if question.startswith("/save "):
            name = question[len("/save "):].strip()
            if not name:
                print("Usage: /save <name>")
                continue
            save_session(name, messages, totals)
            continue

        # LOAD COMMAND
        if question.startswith("/load "):
            name = question[len("/load "):].strip()
            if not name:
                print("Usage: /load <name>")
                continue

            loaded_messages, loaded_totals = load_session(name)
            if loaded_messages is not None:
                messages = trim_history(loaded_messages)
                totals = loaded_totals
            continue

        # EXIT COMMAND
        if question == "/exit":
            print("Goodbye!")
            break

        messages.append({
            "role": "user",
            "content": question,
        })

        messages = trim_history(messages)

        result = stream_response(
            messages,
            model,
            temperature,
        )

        if not result["success"]:
            if messages and messages[-1]["role"] == "user":
                messages.pop()
            continue

        messages.append({
            "role": "assistant",
            "content": result["answer"],
        })

        totals["input_tokens"] += result["input_tokens"]
        totals["output_tokens"] += result["output_tokens"]

        display_usage(
            result["input_tokens"],
            result["output_tokens"],
            result["latency"],
            totals,
        )


# --------------------------------------------------
# 9. ONE-SHOT ASK COMMAND
# --------------------------------------------------

def ask_question(question, model=MODEL, temperature=0.7):
    messages = new_messages()

    messages.append({
        "role": "user",
        "content": question,
    })

    result = stream_response(
        messages,
        model,
        temperature,
    )

    totals = {
        "input_tokens": result["input_tokens"],
        "output_tokens": result["output_tokens"],
    }

    display_usage(
        result["input_tokens"],
        result["output_tokens"],
        result["latency"],
        totals,
    )

    return result["success"]


# --------------------------------------------------
# 10. COMMAND-LINE ARGUMENTS
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Desk - Industrial Supply Assistant (AWS Bedrock)"
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    # ASK COMMAND
    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask one question",
    )
    ask_parser.add_argument("question")
    ask_parser.add_argument("--model", default=MODEL)
    ask_parser.add_argument("--temperature", type=float, default=0.7)

    # CHAT COMMAND
    chat_parser = subparsers.add_parser(
        "chat",
        help="Start an interactive conversation",
    )
    chat_parser.add_argument("--model", default=MODEL)
    chat_parser.add_argument("--temperature", type=float, default=0.7)

    args = parser.parse_args()

    if not 0 <= args.temperature <= 1:
        parser.error("Temperature must be between 0 and 1.")

    if not AWS_ACCESS_KEY_ID or not AWS_SECRET_ACCESS_KEY:
        print(
            "Missing AWS credentials. Set AWS_ACCESS_KEY_ID and "
            "AWS_SECRET_ACCESS_KEY in your .env file.",
            file=sys.stderr,
        )
        return 1

    if args.command == "ask":
        success = ask_question(
            args.question,
            args.model,
            args.temperature,
        )
        return 0 if success else 1

    elif args.command == "chat":
        chat(
            model=args.model,
            temperature=args.temperature,
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
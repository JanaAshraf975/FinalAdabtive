
import os
import time

from dotenv import load_dotenv
from langchain_openrouter import ChatOpenRouter

load_dotenv()

# Model names
ROUTER_MODEL = "openai/gpt-4o-mini"
GENERATOR_MODEL = "openai/gpt-4o-mini"
JUDGE_MODEL = "openai/gpt-4o-mini"

# USD per 1 million tokens
INPUT_PRICE_PER_MILLION = 0.15
OUTPUT_PRICE_PER_MILLION = 0.60

# Cache model instances
_models = {}


# ==============================
# Usage Tracking
# ==============================

_usage_totals = {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0,
    "calls": 0,
}


def reset_usage_totals():
    """Reset usage counters before a new RAG request."""
    global _usage_totals

    _usage_totals = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "calls": 0,
    }


def get_usage_totals():
    """Return total token usage and estimated cost."""
    totals = _usage_totals.copy()

    costs = calculate_token_cost(
        totals["prompt_tokens"],
        totals["completion_tokens"]
    )

    return {
        **totals,
        **costs
    }


# ==============================
# LangChain OpenRouter Model
# ==============================

def _get_chat_model(
    model,
    temperature,
    max_tokens,
    json_mode
):
    """
    Create or return a cached LangChain ChatOpenRouter model.
    """

    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is missing. "
            "Add it to your .env file."
        )

    cache_key = (
        model,
        temperature,
        max_tokens,
        json_mode
    )

    if cache_key not in _models:

        model_kwargs = {}

        if json_mode:
            model_kwargs["response_format"] = {
                "type": "json_object"
            }

        _models[cache_key] = ChatOpenRouter(
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,

            # We keep retry handling in ask_llm()
            max_retries=0,

            model_kwargs=model_kwargs
        )

    return _models[cache_key]


# ==============================
# Token Cost Calculator
# ==============================

def calculate_token_cost(prompt_tokens, completion_tokens):
    """
    Calculate estimated LLM API cost in USD.

    Returns None for costs when token usage is unavailable.
    """

    input_cost = (
        prompt_tokens * INPUT_PRICE_PER_MILLION / 1_000_000
        if prompt_tokens is not None
        else None
    )

    output_cost = (
        completion_tokens * OUTPUT_PRICE_PER_MILLION / 1_000_000
        if completion_tokens is not None
        else None
    )

    total_cost = (
        input_cost + output_cost
        if input_cost is not None and output_cost is not None
        else None
    )

    return {
        "input_cost_usd": input_cost,
        "output_cost_usd": output_cost,
        "total_cost_usd": total_cost,
    }


# ==============================
# Response Helpers
# ==============================

def _extract_response_text(content):
    """Convert LangChain message content into plain text."""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(block.get("text", ""))

        return "\n".join(parts)

    return str(content or "")


def _extract_usage(response):
    """
    Extract token usage from a LangChain AIMessage.

    Supports LangChain usage_metadata and provider token_usage metadata.
    """

    usage = getattr(response, "usage_metadata", None) or {}

    prompt_tokens = usage.get("input_tokens")
    completion_tokens = usage.get("output_tokens")
    total_tokens = usage.get("total_tokens")

    # Fallback to provider response metadata if needed
    if not usage:
        response_metadata = getattr(
            response,
            "response_metadata",
            {}
        ) or {}

        usage = response_metadata.get("token_usage", {}) or {}

        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        total_tokens = usage.get("total_tokens")

    if (
        total_tokens is None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        total_tokens = prompt_tokens + completion_tokens

    return (
        prompt_tokens,
        completion_tokens,
        total_tokens
    )


# ==============================
# LLM Request
# ==============================

def ask_llm(
    prompt,
    model=GENERATOR_MODEL,
    system="Answer using ONLY the provided document context. "
        "Cite sources like [1], [2] after the claims they support. "
        "If the context does not contain the answer, reply exactly: "
        "\"I could not find this in the documents.\"",
    temperature=0,
    max_tokens=800,
    json_mode=False,
    retries=3,
    return_meta=False
):
    """
    Sends a prompt to OpenRouter through LangChain.

    If return_meta=True:
        Returns (text, meta).

    Every successful API call is tracked in usage totals,
    whether return_meta is True or False.
    """

    global _usage_totals

    if retries < 1:
        raise ValueError("retries must be at least 1.")

    # Get LangChain model
    chat_model = _get_chat_model(
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        json_mode=json_mode
    )

    # Prepare messages
    messages = []

    if system:
        messages.append(("system", system))

    messages.append(("human", prompt))

    last_error = None

    for attempt in range(retries):

        try:
            start = time.time()

            # LangChain model invocation
            response = chat_model.invoke(messages)

            latency = time.time() - start

            # Extract generated text
            text = _extract_response_text(
                response.content
            )

            # Extract token usage
            (
                prompt_tokens,
                completion_tokens,
                total_tokens
            ) = _extract_usage(response)

            # Update global usage totals
            _usage_totals["calls"] += 1

            if prompt_tokens is not None:
                _usage_totals["prompt_tokens"] += prompt_tokens

            if completion_tokens is not None:
                _usage_totals["completion_tokens"] += completion_tokens

            if total_tokens is not None:
                _usage_totals["total_tokens"] += total_tokens

            # Calculate request cost
            costs = calculate_token_cost(
                prompt_tokens,
                completion_tokens
            )

            if not return_meta:
                return text

            # Request metadata
            meta = {
                "model": model,
                "latency": round(latency, 3),
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
                **costs
            }

            return text, meta

        except Exception as e:

            last_error = e

            if attempt < retries - 1:
                time.sleep(2 ** attempt)

    raise RuntimeError(
        f"LLM call failed after {retries} attempts: {last_error}"
    )


# ==============================
# Standalone Testing
# ==============================

if __name__ == "__main__":

    while True:

        question = input(
            "Enter your question (or 'q' to quit): "
        ).strip()

        if question.lower() == "q":
            break

        if not question:
            continue

        reset_usage_totals()

        answer, meta = ask_llm(
            question,
            return_meta=True
        )

        print("\nAnswer:")
        print(answer)

        print("\n--- TOKEN USAGE ---")
        print("Input Tokens:", meta["prompt_tokens"])
        print("Output Tokens:", meta["completion_tokens"])
        print("Total Tokens:", meta["total_tokens"])

        print("\n--- REQUEST COST ---")

        for key in (
            "input_cost_usd",
            "output_cost_usd",
            "total_cost_usd"
        ):
            value = meta[key]

            if value is None:
                print(f"{key}: Not available")
            else:
                print(f"{key}: ${value:.10f}")

        totals = get_usage_totals()

        print("\n--- TOTAL USAGE ---")
        print("LLM Calls:", totals["calls"])
        print("Total Tokens:", totals["total_tokens"])
        print("Total Cost: ${:.10f}".format(
            totals["total_cost_usd"]
        ))

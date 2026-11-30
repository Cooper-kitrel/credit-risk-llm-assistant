"""Check the LLM connection and which structured-output features the model supports.

    python -m src.llm_check

Never prints the API key. Safe to run any time (a handful of small requests).
"""

from __future__ import annotations

import json
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

from src.preprocess import load_config

DEFAULT_BASE_URL = "https://api.tokenfactory.nebius.com/v1/"
SAMPLE = "I want to borrow $15k over 3 years for my credit cards. I make $65k and my credit score is about 700."
FIELDS = {
    "loan_amnt": {"type": ["number", "null"], "description": "Requested loan amount in dollars"},
    "term_months": {"type": ["integer", "null"], "description": "36 or 60"},
    "annual_inc": {"type": ["number", "null"], "description": "Annual income in dollars"},
    "fico_score": {"type": ["number", "null"], "description": "Credit score"},
}


def timed(label: str, fn):
    start = time.perf_counter()
    try:
        result = fn()
        print(f"[OK]   {label} ({time.perf_counter() - start:.1f}s)")
        return result
    except Exception as exc:  # report and keep going: this is a diagnostic
        print(f"[FAIL] {label} ({time.perf_counter() - start:.1f}s): {type(exc).__name__}: {str(exc)[:300]}")
        return None


def main() -> None:
    load_dotenv()
    key = os.getenv("NEBIUS_API_KEY")
    if not key or key == "your_key_here":
        raise SystemExit("NEBIUS_API_KEY is not set. Copy .env.example to .env and add your key.")
    base_url = os.getenv("NEBIUS_BASE_URL", DEFAULT_BASE_URL)
    model = os.getenv("LLM_MODEL")
    if not model:
        raise SystemExit("LLM_MODEL is not set in .env.")

    cfg = load_config()
    extra = {"chat_template_kwargs": {"enable_thinking": cfg["llm"]["enable_thinking"]}}
    client = OpenAI(api_key=key, base_url=base_url)
    print(f"Base URL: {base_url}\nModel:    {model}\n")

    # 1. model availability
    ids = timed("list models", lambda: [m.id for m in client.models.list()])
    if ids is not None:
        print(f"       configured model available: {model in ids}")

    # 2. plain answer with reasoning off
    r = timed("plain reply (reasoning off)", lambda: client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "Reply with OK"}],
        max_tokens=20, temperature=0, extra_body=extra))
    if r:
        print(f"       reply: {r.choices[0].message.content!r}")

    system = ("Extract loan details from the user's message. Use null for anything not stated. "
              "Return only JSON with keys: " + ", ".join(FIELDS))

    # 3. JSON mode
    r = timed("JSON mode (response_format=json_object)", lambda: client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": system}, {"role": "user", "content": SAMPLE}],
        response_format={"type": "json_object"}, max_tokens=300, temperature=0, extra_body=extra))
    if r:
        content = r.choices[0].message.content
        print(f"       raw: {content!r}")
        try:
            print(f"       parsed: {json.loads(content)}")
        except (TypeError, json.JSONDecodeError):
            print("       parsed: NOT valid JSON")

    # 4. tool / function calling
    tool = {"type": "function", "function": {
        "name": "record_loan_details",
        "description": "Record the loan details stated by the user.",
        "parameters": {"type": "object", "properties": FIELDS, "required": list(FIELDS)},
    }}
    r = timed("tool calling (forced tool_choice)", lambda: client.chat.completions.create(
        model=model, messages=[{"role": "system", "content": "Extract loan details. Use null for anything not stated."},
                               {"role": "user", "content": SAMPLE}],
        tools=[tool], tool_choice={"type": "function", "function": {"name": "record_loan_details"}},
        max_tokens=300, temperature=0, extra_body=extra))
    if r:
        calls = r.choices[0].message.tool_calls or []
        if calls:
            print(f"       arguments: {calls[0].function.arguments}")
        else:
            print(f"       no tool call returned; content: {r.choices[0].message.content!r}")

    print("\nExpected values: loan_amnt 15000, term_months 36, annual_inc 65000, fico_score 700")


if __name__ == "__main__":
    main()

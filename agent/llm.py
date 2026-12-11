"""LLM access: Groq first, with Gemini and a smaller Groq model as backups."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


# Tried in order. Each has its own free-tier limit, so a rate limit on one
# is covered by the next.
MODELS = [
    ("groq", "openai/gpt-oss-120b"),
    ("gemini", "gemini-3.5-flash"),
    ("groq", "openai/gpt-oss-20b"),
    ("gemini", "gemini-3.5-flash-lite"),
]


def _models() -> list:
    """Return the chat models whose provider has an API key."""
    models = []
    for provider, name in MODELS:
        if provider == "groq" and os.getenv("GROQ_API_KEY"):
            models.append(ChatGroq(model=name, temperature=0, max_retries=0, timeout=30))
        elif provider == "gemini" and os.getenv("GOOGLE_API_KEY"):
            models.append(ChatGoogleGenerativeAI(model=name, max_retries=1, timeout=30))
    if not models:
        raise RuntimeError("No API key found. Add GROQ_API_KEY or GOOGLE_API_KEY to .env")
    return models


def ask(messages: list, tools: list | None = None, schema: type | None = None):
    """Call the LLM, optionally with tools or a structured output schema."""
    models = _models()
    if tools:
        models = [m.bind_tools(tools) for m in models]
    elif schema:
        models = [m.with_structured_output(schema, method="json_schema") for m in models]
    # If the first model errors (rate limit, outage), the next one is tried.
    result = models[0].with_fallbacks(models[1:]).invoke(messages)
    if result is None:
        raise ValueError("The model returned no structured output")
    return result

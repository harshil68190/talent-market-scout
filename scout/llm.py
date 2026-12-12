"""LLM factory + structured-output helper with retries and an optional fallback model."""
import os
from dotenv import load_dotenv

load_dotenv()
DEFAULTS = {"anthropic": "claude-sonnet-4-5", "openai": "gpt-4o-mini", "google": "gemini-2.0-flash"}


def _make(model: str | None = None):
    provider = os.getenv("LLM_PROVIDER", "anthropic").lower()
    model = model or os.getenv("MODEL") or DEFAULTS[provider]
    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model, temperature=0, timeout=60, max_retries=2)
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(model=model, temperature=0)
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=model, temperature=0, timeout=60, max_retries=2)


def get_llm():
    return _make()


def structured(schema, messages, attempts: int = 2):
    """Call the model with a Pydantic schema. Retry on malformed output, then try FALLBACK_MODEL."""
    models = [None] + ([os.environ["FALLBACK_MODEL"]] if os.getenv("FALLBACK_MODEL") else [])
    last = None
    for m in models:
        runnable = _make(m).with_structured_output(schema)
        for _ in range(attempts):
            try:
                out = runnable.invoke(messages)
                if out is None:
                    raise ValueError("empty structured output")
                return out
            except Exception as e:  # validation errors, API errors, etc.
                last = e
    raise RuntimeError(f"Structured output failed for {schema.__name__}: {last}") from last

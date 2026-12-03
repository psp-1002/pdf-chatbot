"""Small helpers shared by the graph builder and the agent: model access, retries, parsing."""
import json
import os
import re
import time

_last_call = [0.0]


def default_model(kind="chat"):
    """Model name. KG_EXTRACT_MODEL (graph building) and KG_CHAT_MODEL (answering) can be set in .env;
    otherwise the CHAT_MODEL defined in rag.py is used. Each model has its own daily quota."""
    if kind == "extract":
        m = os.getenv("KG_EXTRACT_MODEL")
        if m:
            return m
    m = os.getenv("KG_CHAT_MODEL")
    if m:
        return m
    try:
        from rag import CHAT_MODEL
        return CHAT_MODEL
    except Exception:
        return "gemini-2.5-flash"


def get_llm(temperature=0.0, kind="chat"):
    """Gemini chat model. Function calling (used by the agent) needs API version v1beta."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    version = os.getenv("KG_API_VERSION", "v1beta")
    os.environ.setdefault("GOOGLE_GENAI_API_VERSION", version)
    model = default_model(kind)
    try:
        return ChatGoogleGenerativeAI(model=model, temperature=temperature, api_version=version)
    except Exception:  # older library without the api_version option; the environment variable above still applies
        return ChatGoogleGenerativeAI(model=model, temperature=temperature)


class QuotaExhausted(RuntimeError):
    """The free-tier daily request limit is used up. Retrying will not help until it resets."""


def _quota_message(msg):
    wait = re.search(r"retry in ([0-9hms.]+)", msg)
    model = re.search(r"model: ([\w.\-]+)", msg)
    return ("Daily free-tier request limit reached for model '%s' (Google says retry in %s; daily limits reset at midnight "
            "Pacific time). Options: wait for the reset, set KG_CHAT_MODEL and KG_EXTRACT_MODEL in .env to a model that has "
            "its own quota, or enable billing in Google AI Studio."
            % (model.group(1) if model else default_model(), wait.group(1).rstrip(".") if wait else "later"))


def text_of(resp):
    """Return plain text from a model reply (content can be a string or a list of parts)."""
    c = getattr(resp, "content", resp)
    if isinstance(c, str):
        return c
    parts = []
    for p in c or []:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type", "text") == "text":
            parts.append(p.get("text", ""))
    return "".join(parts)


def pace():
    """Wait so that model calls are at least KG_MIN_INTERVAL seconds apart (default 3)."""
    gap = float(os.getenv("KG_MIN_INTERVAL", "3"))
    wait = _last_call[0] + gap - time.time()
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.time()


def _retry_delay(msg):
    m = re.search(r"retry in ([\d.]+)\s*s", msg, re.I) or re.search(r"retryDelay\W+(\d+)", msg)
    return float(m.group(1)) if m else None


def with_retry(fn, tries=6, on_wait=None):
    """Call fn(); on a rate limit (429) or a temporary server error, wait and try again."""
    for attempt in range(1, tries + 1):
        try:
            pace()
            return fn()
        except Exception as e:
            msg = str(e)
            rate = "429" in msg or "RESOURCE_EXHAUSTED" in msg
            transient = any(s in msg for s in ("503", "UNAVAILABLE", "overloaded", "500 INTERNAL", "DEADLINE"))
            if rate and ("PerDay" in msg or "per day" in msg.lower()):
                raise QuotaExhausted(_quota_message(msg)) from e     # waiting a minute cannot fix a daily limit
            if attempt == tries or not (rate or transient):
                raise
            if rate:
                delay = min((_retry_delay(msg) or 30) + 2, 75)
            else:
                delay = 4 * attempt
            if on_wait:
                on_wait(delay)
            time.sleep(delay)


def parse_json(text):
    """Parse JSON from a model reply, tolerating code fences and extra words around it."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I)
    try:
        return json.loads(t)
    except Exception:
        pass
    a, b = t.find("{"), t.rfind("}")
    if a != -1 and b > a:
        try:
            return json.loads(t[a : b + 1])
        except Exception:
            return None
    return None

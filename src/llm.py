"""Minimal Groq client (OpenAI-compatible chat endpoint) using only the standard library."""
import http.client
import json
import re
import socket
import time
import urllib.error
import urllib.request

from . import config

DEFAULT_MODEL = "openai/gpt-oss-120b"          # change with GROQ_MODEL in .env (run list_models.py to see choices)
PREFERRED = ["gpt-oss-120b", "llama-3.3-70b", "gpt-oss-20b", "llama-3.1-8b", "qwen"]
EXCLUDE = ("whisper", "tts", "orpheus", "guard", "safeguard", "embed", "playai", "distil")
_STATE = {"model": None}                      # model actually in use (set after auto-recovery or a successful call)
DEFAULT_BASE = "https://api.groq.com/openai/v1"


class LLMError(Exception):
    pass


def _request(url, key, payload=None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST" if payload is not None else "GET", headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {key}",
        "User-Agent": "aquapulse/1.0"})        # a default Python user-agent is blocked by some API gateways
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def parse_json(text):
    """Accept plain JSON, ```json fenced JSON, or JSON surrounded by chatter."""
    t = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(t)
    except ValueError:
        a, b = t.find("{"), t.rfind("}")
        if a != -1 and b > a:
            try:
                return json.loads(t[a:b + 1])
            except ValueError:
                pass
    raise LLMError("the model did not return valid JSON")


def pick_model(models):
    """Choose a general chat model from the account's model list (skips speech and safety-filter models)."""
    ok = [m for m in models if not any(x in m.lower() for x in EXCLUDE)]
    for pref in PREFERRED:
        for m in ok:
            if pref in m.lower():
                return m
    return ok[0] if ok else None


def current_model():
    return _STATE["model"] or config.get("GROQ_MODEL", DEFAULT_MODEL)


def _model_params(payload, model):
    payload["model"] = model
    if "gpt-oss" in model.lower() and "reasoning_effort" not in payload:
        payload["reasoning_effort"] = "low"      # reasoning models: keep thinking short so the JSON is not cut off
    elif "gpt-oss" not in model.lower():
        payload.pop("reasoning_effort", None)


def chat_json(system, user, max_tokens=1200, timeout=45):
    key = config.get("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY is not set")
    base = config.get("GROQ_BASE_URL", DEFAULT_BASE).rstrip("/")
    payload = {"temperature": 0.2, "max_tokens": max_tokens,
               "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "response_format": {"type": "json_object"}}
    _model_params(payload, current_model())
    data, auto_tried = None, False
    for attempt in range(6):
        try:
            data = _request(base + "/chat/completions", key, payload, timeout)
            break
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if e.code == 429 and attempt < 2:                      # rate limited: wait briefly and retry
                try:
                    wait = float(e.headers.get("retry-after") or 2)
                except ValueError:
                    wait = 2
                time.sleep(min(wait, 10))
                continue
            if e.code == 404 and "model_not_found" in body and not auto_tried:
                auto_tried = True                                  # configured model is gone: pick a valid one
                try:
                    chosen = pick_model(list_models())
                except LLMError:
                    chosen = None
                if chosen and chosen != payload["model"]:
                    _STATE["model"] = chosen
                    _model_params(payload, chosen)
                    continue
            if e.code == 400:                                      # drop optional parameters this model may not accept
                dropped = False
                for key in ("response_format", "reasoning_effort"):
                    if key in payload:
                        payload.pop(key)
                        dropped = True
                        break
                if dropped:
                    continue
            hint = " (run `python list_models.py` to see valid model names)" if e.code in (400, 404) else ""
            raise LLMError(f"HTTP {e.code}: {body}{hint}")
        except urllib.error.URLError as e:
            raise LLMError(f"network error: {e.reason}")
        except (socket.timeout, TimeoutError):
            raise LLMError("the request timed out")
        except (http.client.HTTPException, OSError) as e:      # connection reset / dropped mid-reply
            raise LLMError(f"connection problem: {e}")
    if data is None:
        raise LLMError("too many retries (rate limit?)")
    try:
        choice = data["choices"][0]
        text = choice["message"].get("content")
    except (KeyError, IndexError, TypeError, AttributeError):
        raise LLMError("unexpected response format")
    if not text or not text.strip():
        reason = choice.get("finish_reason")
        raise LLMError("the model returned no text" + (" (it ran out of tokens while thinking)" if reason == "length" else ""))
    _STATE["model"] = payload["model"]
    return parse_json(text)


def list_models():
    key = config.get("GROQ_API_KEY")
    if not key:
        raise LLMError("GROQ_API_KEY is not set")
    base = config.get("GROQ_BASE_URL", DEFAULT_BASE).rstrip("/")
    try:
        data = _request(base + "/models", key)
    except urllib.error.HTTPError as e:
        raise LLMError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
    except urllib.error.URLError as e:
        raise LLMError(f"network error: {e.reason}")
    except (http.client.HTTPException, OSError) as e:
        raise LLMError(f"connection problem: {e}")
    return sorted(m["id"] for m in data.get("data", []))

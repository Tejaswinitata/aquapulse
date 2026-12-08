"""Telegram alerts (standard library only)."""
import http.client
import json
import urllib.error
import urllib.request

from . import config


class NotifyError(Exception):
    pass


def telegram_configured():
    return bool(config.get("TELEGRAM_BOT_TOKEN") and config.get("TELEGRAM_CHAT_ID"))


def _call(method_name, payload=None, timeout=15):
    """Call a Telegram Bot API method. Error messages never include the URL (it contains the bot token)."""
    token = config.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise NotifyError("TELEGRAM_BOT_TOKEN is not set")
    base = config.get("TELEGRAM_BASE_URL", "https://api.telegram.org").rstrip("/")
    req = urllib.request.Request(
        f"{base}/bot{token}/{method_name}", method="GET" if payload is None else "POST",
        headers={"Content-Type": "application/json"},
        data=None if payload is None else json.dumps(payload).encode("utf-8"))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            desc = json.loads(e.read().decode("utf-8")).get("description", "")
        except ValueError:
            desc = ""
        raise NotifyError(f"Telegram error {e.code}: {desc}")
    except urllib.error.URLError as e:
        raise NotifyError(f"network error: {e.reason}")
    except (http.client.HTTPException, OSError) as e:
        raise NotifyError(f"connection problem: {type(e).__name__}")
    if not data.get("ok"):
        raise NotifyError(f"Telegram error: {data.get('description', 'unknown')}")
    return data


def send_telegram(text, timeout=15):
    chat = config.get("TELEGRAM_CHAT_ID")
    if not chat:
        raise NotifyError("TELEGRAM_CHAT_ID is not set")
    return _call("sendMessage", {"chat_id": chat, "text": text, "disable_web_page_preview": True}, timeout)


def get_chat_ids(timeout=15):
    """{chat_id: name} for everyone who has messaged the bot (used once, to find your chat id)."""
    data = _call("getUpdates", None, timeout)
    chats = {}
    for u in data.get("result", []):
        m = u.get("message") or u.get("channel_post") or {}
        c = m.get("chat")
        if c and "id" in c:
            chats[c["id"]] = c.get("first_name") or c.get("title") or c.get("username") or "(no name)"
    return chats

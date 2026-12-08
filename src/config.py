"""Settings: real environment variables first, then the .env file in the project folder.
The .env file is read fresh on every call, so editing it does not need a restart.
NEVER put keys in code or share the .env file."""
import os
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _file_values(path=None):
    path = Path(path or ENV_PATH)
    out = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8-sig").splitlines():   # utf-8-sig: Notepad adds a BOM
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip().strip('"').strip("'")
        if k.strip() and v:
            out[k.strip()] = v
    return out


def get(name, default=None):
    v = os.environ.get(name)
    if v:
        return v
    return _file_values().get(name, default)

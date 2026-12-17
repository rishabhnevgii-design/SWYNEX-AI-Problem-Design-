"""Configuration loading for the CloudDesk Q&A prototype.

Reads settings from process environment variables and an optional local ``.env``
file without ever persisting or logging secret API keys.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_KB_PATH = ROOT_DIR / "data" / "knowledge_base.json"
DEFAULT_EVAL_PATH = ROOT_DIR / "data" / "eval_questions.json"

_PLACEHOLDER_KEYS = {
    "",
    "your_gemini_api_key_here",
    "your-api-key-here",
    "changeme",
}


def load_dotenv_file(dotenv_path: Path | None = None) -> dict[str, str]:
    """Parse key=value pairs from a local .env file if it exists."""
    path = dotenv_path or (ROOT_DIR / ".env")
    loaded: dict[str, str] = {}
    if not path.exists():
        return loaded
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            loaded[key] = value
    return loaded


def _get_setting(name: str, dotenv_values: dict[str, str], default: str = "") -> str:
    """Return environment variable value, falling back to parsed .env values."""
    env_val = os.environ.get(name)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return dotenv_values.get(name, default).strip()


@dataclass(frozen=True)
class AppConfig:
    """Runtime settings for retrieval, generation, and safety thresholds."""

    gemini_api_key: str | None
    chat_model: str = "gemini-2.5-flash"
    embed_model: str = "gemini-embedding-001"
    mode: str = "auto"  # "auto" | "gemini" | "offline"
    top_k: int = 3
    min_retrieval_score: float = 0.14
    kb_path: Path = DEFAULT_KB_PATH

    @property
    def has_api_key(self) -> bool:
        """Return True when a non-placeholder Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key not in _PLACEHOLDER_KEYS)


def load_config(
    mode: str | None = None,
    kb_path: Path | None = None,
    dotenv_path: Path | None = None,
) -> AppConfig:
    """Build an AppConfig from environment variables and optional overrides."""
    dotenv_values = load_dotenv_file(dotenv_path)
    raw_key = _get_setting("GEMINI_API_KEY", dotenv_values) or _get_setting(
        "GOOGLE_API_KEY", dotenv_values
    )
    api_key = None if raw_key in _PLACEHOLDER_KEYS else raw_key

    resolved_mode = (mode or _get_setting("CLOUDDESK_MODE", dotenv_values, "auto")).lower()
    if resolved_mode not in {"auto", "gemini", "offline"}:
        raise ValueError(f"Unsupported mode '{resolved_mode}'. Use auto, gemini, or offline.")

    top_k = int(_get_setting("CLOUDDESK_TOP_K", dotenv_values, "3"))
    min_score = float(_get_setting("CLOUDDESK_MIN_SCORE", dotenv_values, "0.14"))
    chat_model = _get_setting("GEMINI_CHAT_MODEL", dotenv_values, "gemini-2.5-flash")
    embed_model = _get_setting("GEMINI_EMBED_MODEL", dotenv_values, "gemini-embedding-001")

    return AppConfig(
        gemini_api_key=api_key,
        chat_model=chat_model,
        embed_model=embed_model,
        mode=resolved_mode,
        top_k=top_k,
        min_retrieval_score=min_score,
        kb_path=kb_path or DEFAULT_KB_PATH,
    )

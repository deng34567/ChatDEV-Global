from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

PUPPETEER_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GLOBAL_CONFIG_PATH = PUPPETEER_ROOT / "config" / "global.yaml"

ENV_MODEL_PATH = "CHATDEV_MODEL_PATH"
ENV_OPENAI_BASE_URL = "CHATDEV_OPENAI_BASE_URL"
ENV_OPENAI_API_KEY = "CHATDEV_OPENAI_API_KEY"
ENV_AGENT_MODEL_PATH = "CHATDEV_AGENT_MODEL_PATH"
ENV_AGENT_OPENAI_BASE_URL = "CHATDEV_AGENT_OPENAI_BASE_URL"
ENV_AGENT_OPENAI_API_KEY = "CHATDEV_AGENT_OPENAI_API_KEY"
ENV_SELECTOR_MODEL_PATH = "CHATDEV_SELECTOR_MODEL_PATH"
ENV_SELECTOR_OPENAI_BASE_URL = "CHATDEV_SELECTOR_OPENAI_BASE_URL"
ENV_SELECTOR_OPENAI_API_KEY = "CHATDEV_SELECTOR_OPENAI_API_KEY"


def _load_yaml_dict(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


def _ensure_model_routing(data: dict) -> dict:
    routing = data.setdefault("model_routing", {})
    if not isinstance(routing, dict):
        routing = {}
        data["model_routing"] = routing

    for role in ("agent", "selector"):
        role_config = routing.setdefault(role, {})
        if not isinstance(role_config, dict):
            routing[role] = {}

    return routing


def load_global_config(config_path: str | Path | None = None) -> dict:
    path = Path(config_path) if config_path is not None else DEFAULT_GLOBAL_CONFIG_PATH
    if not path.is_absolute():
        path = (PUPPETEER_ROOT / path).resolve()

    data = copy.deepcopy(_load_yaml_dict(path))
    api_keys = data.setdefault("api_keys", {})
    model_routing = _ensure_model_routing(data)

    openai_api_key = os.environ.get(ENV_OPENAI_API_KEY, "").strip()
    if openai_api_key:
        api_keys["openai_api_key"] = openai_api_key

    openai_base_url = os.environ.get(ENV_OPENAI_BASE_URL, "").strip()
    if openai_base_url:
        api_keys["openai_base_url"] = openai_base_url

    model_path = os.environ.get(ENV_MODEL_PATH, "").strip()
    if model_path:
        data["model_weight_path"] = model_path

    agent_model_path = os.environ.get(ENV_AGENT_MODEL_PATH, "").strip()
    if agent_model_path:
        model_routing["agent"]["api_model_name"] = agent_model_path

    agent_openai_base_url = os.environ.get(ENV_AGENT_OPENAI_BASE_URL, "").strip()
    if agent_openai_base_url:
        model_routing["agent"]["openai_base_url"] = agent_openai_base_url

    agent_openai_api_key = os.environ.get(ENV_AGENT_OPENAI_API_KEY, "").strip()
    if agent_openai_api_key:
        model_routing["agent"]["openai_api_key"] = agent_openai_api_key

    selector_model_path = os.environ.get(ENV_SELECTOR_MODEL_PATH, "").strip()
    if selector_model_path:
        model_routing["selector"]["api_model_name"] = selector_model_path

    selector_openai_base_url = os.environ.get(ENV_SELECTOR_OPENAI_BASE_URL, "").strip()
    if selector_openai_base_url:
        model_routing["selector"]["openai_base_url"] = selector_openai_base_url

    selector_openai_api_key = os.environ.get(ENV_SELECTOR_OPENAI_API_KEY, "").strip()
    if selector_openai_api_key:
        model_routing["selector"]["openai_api_key"] = selector_openai_api_key

    return data


def apply_runtime_env_overrides(args) -> None:
    model_path = str(getattr(args, "model_path", "") or "").strip()
    if model_path:
        os.environ[ENV_MODEL_PATH] = model_path

    openai_base_url = str(getattr(args, "openai_base_url", "") or "").strip()
    if openai_base_url:
        os.environ[ENV_OPENAI_BASE_URL] = openai_base_url

    openai_api_key = str(getattr(args, "openai_api_key", "") or "").strip()
    if openai_api_key:
        os.environ[ENV_OPENAI_API_KEY] = openai_api_key

    agent_model_path = str(getattr(args, "agent_model_path", "") or "").strip()
    if agent_model_path:
        os.environ[ENV_AGENT_MODEL_PATH] = agent_model_path

    agent_openai_base_url = str(getattr(args, "agent_openai_base_url", "") or "").strip()
    if agent_openai_base_url:
        os.environ[ENV_AGENT_OPENAI_BASE_URL] = agent_openai_base_url

    agent_openai_api_key = str(getattr(args, "agent_openai_api_key", "") or "").strip()
    if agent_openai_api_key:
        os.environ[ENV_AGENT_OPENAI_API_KEY] = agent_openai_api_key

    selector_model_path = str(getattr(args, "selector_model_path", "") or "").strip()
    if selector_model_path:
        os.environ[ENV_SELECTOR_MODEL_PATH] = selector_model_path

    selector_openai_base_url = str(getattr(args, "selector_openai_base_url", "") or "").strip()
    if selector_openai_base_url:
        os.environ[ENV_SELECTOR_OPENAI_BASE_URL] = selector_openai_base_url

    selector_openai_api_key = str(getattr(args, "selector_openai_api_key", "") or "").strip()
    if selector_openai_api_key:
        os.environ[ENV_SELECTOR_OPENAI_API_KEY] = selector_openai_api_key


def get_role_model_routing(role: str) -> dict:
    if role not in {"agent", "selector"}:
        raise ValueError(f"Unsupported role for model routing: {role}")

    global_config = load_global_config()
    api_keys = global_config.get("api_keys", {})
    routing = _ensure_model_routing(global_config)
    role_config = routing.get(role, {})

    if role == "agent":
        resolved_api_model_name = str(
            role_config.get("api_model_name")
            or role_config.get("model_path")
            or global_config.get("model_weight_path", "")
            or ""
        ).strip()
    else:
        resolved_api_model_name = str(
            role_config.get("api_model_name")
            or role_config.get("model_path")
            or ""
        ).strip()

    resolved_model_name = str(role_config.get("model_name", "") or "").strip()
    if not resolved_model_name and resolved_api_model_name:
        resolved_model_name = Path(resolved_api_model_name).name

    return {
        "model_name": resolved_model_name,
        "api_model_name": resolved_api_model_name,
        "openai_base_url": str(
            role_config.get("openai_base_url")
            or api_keys.get("openai_base_url", "")
            or ""
        ).strip(),
        "openai_api_key": str(
            role_config.get("openai_api_key")
            or api_keys.get("openai_api_key", "")
            or ""
        ).strip(),
    }


def get_model_weight_path(default: str = "") -> str:
    routing = get_role_model_routing("agent")
    return str(routing.get("api_model_name") or load_global_config().get("model_weight_path", default) or default).strip()


def resolve_model_identifier(fallback: str) -> str:
    return resolve_agent_model_identifier(fallback)


def resolve_agent_model_identifier(fallback: str) -> str:
    model_path = str(get_role_model_routing("agent").get("api_model_name", "") or "").strip()
    return model_path or fallback


def resolve_selector_model_identifier(fallback: str) -> str:
    model_path = str(get_role_model_routing("selector").get("api_model_name", "") or "").strip()
    return model_path or fallback

"""加载 config.json 和环境变量配置。"""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")

_DEFAULTS = {"persona": {"name": "", "tagline": ""}, "contact": {}, "links": []}


def load_config() -> dict:
    """读取 config.json。返回含 persona/contact/links 的字典。"""
    cfg_path = ROOT_DIR / "config.json"
    if not cfg_path.exists():
        return json.loads(json.dumps(_DEFAULTS))
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_api_keys() -> dict:
    """从环境变量读取 API key（.env 已加载）。"""
    return {
        "deepseek": os.environ.get("DEEPSEEK_API_KEY", ""),
        "zhipu": os.environ.get("ZHIPU_API_KEY", ""),
    }


def get_rate_limit() -> int:
    """每分钟每个访客 IP 允许的最大消息数（config.json 可配，默认 10，0 或负数不限流）。"""
    return int(load_config().get("rate_limit", {}).get("max_messages_per_minute", 10))

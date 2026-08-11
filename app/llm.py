"""DeepSeek 对话补全客户端（OpenAI 兼容协议）。"""
import os

from openai import OpenAI, APITimeoutError, APIConnectionError, RateLimitError

_DEFAULT_BASE_URL = "https://api.deepseek.com"


def chat_completion(messages: list[dict], model: str = "deepseek-chat",
                    temperature: float = 0.7, max_tokens: int = 1024) -> str:
    """调用 DeepSeek 对话补全，返回助手文本。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", _DEFAULT_BASE_URL)
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY 未设置")
    client = OpenAI(api_key=api_key, base_url=base_url)
    for attempt in (1, 2):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except (APITimeoutError, APIConnectionError, RateLimitError):
            if attempt == 1:
                continue
            raise

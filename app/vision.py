"""智谱 GLM-4V-Flash 图片描述客户端（OpenAI 兼容协议，免费额度）。"""
import base64
import os

from openai import OpenAI

_ZHIPU_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
_MODEL = "glm-4v-flash"
_DEFAULT_PROMPT = "请详细描述这张图片的内容，尤其关注与个人能力、项目、作品相关的信息。"


def _image_data_url(image_path: str) -> str:
    ext = os.path.splitext(image_path)[1].lstrip(".").lower() or "png"
    mime = {"jpg": "jpeg", "jpeg": "jpeg", "png": "png",
            "gif": "gif", "webp": "webp"}.get(ext, "png")
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:image/{mime};base64,{b64}"


def describe_image(image_path: str, prompt: str = _DEFAULT_PROMPT) -> str:
    """调用 GLM-4V-Flash 描述图片，返回文字描述。"""
    api_key = os.environ.get("ZHIPU_API_KEY", "")
    if not api_key:
        raise RuntimeError("ZHIPU_API_KEY 未设置")
    client = OpenAI(api_key=api_key, base_url=_ZHIPU_BASE_URL)
    resp = client.chat.completions.create(
        model=_MODEL,
        messages=[{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": _image_data_url(image_path)}},
            ],
        }],
        max_tokens=800,
    )
    return resp.choices[0].message.content or ""

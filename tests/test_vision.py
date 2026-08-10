from app import vision


class _FakeResp:
    choices = [type("C", (), {"message": type("M", (), {"content": "这是一张项目首页截图"})})()]


class _FakeCompletions:
    def create(self, **kwargs):
        return _FakeResp()


class _FakeClient:
    def __init__(self, **kwargs):
        self.chat = type("C", (), {"completions": _FakeCompletions()})()


def _make_image(tmp_path):
    img = tmp_path / "shot.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    return img


def test_describe_image_returns_description(monkeypatch, tmp_path):
    monkeypatch.setenv("ZHIPU_API_KEY", "sk-zp")
    monkeypatch.setattr(vision, "OpenAI", _FakeClient)
    desc = vision.describe_image(str(_make_image(tmp_path)))
    assert "首页截图" in desc


def test_describe_image_raises_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("ZHIPU_API_KEY", raising=False)
    try:
        vision.describe_image(str(_make_image(tmp_path)))
        assert False, "should have raised"
    except RuntimeError as e:
        assert "ZHIPU_API_KEY" in str(e)

import openai

from app import llm


class _FakeCompletions:
    def __init__(self, text):
        self._text = text

    def create(self, **kwargs):
        class Resp:
            class Choice:
                message = type("M", (), {"content": self._text})()
            choices = [Choice]
        return Resp


class _FakeClient:
    def __init__(self, api_key=None, base_url=None):
        self.api_key = api_key
        self.base_url = base_url
        self.chat = type("C", (), {"completions": _FakeCompletions("你好，我是张三。")})()


def test_chat_completion_returns_text(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(llm, "OpenAI", _FakeClient)
    assert llm.chat_completion([{"role": "user", "content": "你好"}]) == "你好，我是张三。"


def test_chat_completion_uses_deepseek_config(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    seen = {}
    class CapturingClient(_FakeClient):
        def __init__(self, api_key=None, base_url=None):
            seen["api_key"] = api_key
            seen["base_url"] = base_url
            super().__init__(api_key=api_key, base_url=base_url)
    monkeypatch.setattr(llm, "OpenAI", CapturingClient)
    llm.chat_completion([{"role": "user", "content": "hi"}])
    assert seen["api_key"] == "sk-test"
    assert seen["base_url"] == "https://api.deepseek.com"


def test_chat_completion_raises_without_key(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    try:
        llm.chat_completion([{"role": "user", "content": "hi"}])
        assert False, "should have raised"
    except RuntimeError as e:
        assert "DEEPSEEK_API_KEY" in str(e)


def test_chat_completion_retries_on_transient_error(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    call_count = [0]

    class _RetryCompletions:
        def create(self, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise openai.APITimeoutError("timeout")
            class Resp:
                class Choice:
                    message = type("M", (), {"content": "success after retry"})()
                choices = [Choice]
            return Resp

    class _RetryClient:
        def __init__(self, api_key=None, base_url=None):
            self.chat = type("C", (), {"completions": _RetryCompletions()})()

    monkeypatch.setattr(llm, "OpenAI", _RetryClient)
    result = llm.chat_completion([{"role": "user", "content": "hello"}])
    assert result == "success after retry"
    assert call_count[0] == 2

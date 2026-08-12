from fastapi.testclient import TestClient

from app import main


def test_index_serves_html(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "STATIC_DIR", tmp_path)
    (tmp_path / "index.html").write_text("<html>hello</html>", encoding="utf-8")
    client = TestClient(main.app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "hello" in resp.text


def test_api_config_returns_persona_and_contact(monkeypatch, tmp_path):
    monkeypatch.setattr(main.config, "ROOT_DIR", tmp_path)
    (tmp_path / "config.json").write_text(
        '{"persona": {"name": "张三", "tagline": "全栈工程师"}, '
        '"contact": {"wechat": "zs_wechat"}, "links": []}',
        encoding="utf-8")
    client = TestClient(main.app)
    data = client.get("/api/config").json()
    assert data["name"] == "张三"
    assert data["contact"]["wechat"] == "zs_wechat"


def test_api_chat_returns_reply(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "KNOWLEDGE_DIR", tmp_path)
    (tmp_path / "自我介绍.md").write_text("我是张三，擅长后端开发。", encoding="utf-8")
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr("app.chat.llm.chat_completion",
                        lambda msgs: "我是张三，擅长后端。")
    client = TestClient(main.app)
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "你是做什么的"})
    assert resp.status_code == 200
    assert "后端" in resp.json()["reply"]


def test_api_chat_keeps_history(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "KNOWLEDGE_DIR", tmp_path)
    monkeypatch.setattr(main, "_index", None)
    seen = []
    monkeypatch.setattr("app.chat.llm.chat_completion",
                        lambda msgs: (seen.append([m["role"] for m in msgs]), "ok")[1])
    client = TestClient(main.app)
    client.post("/api/chat", json={"session_id": "s2", "message": "你好"})
    client.post("/api/chat", json={"session_id": "s2", "message": "你叫什么"})
    assert seen[-1].count("user") == 2  # 第二轮携带历史


def test_api_chat_evicts_oldest_session_when_over_max(monkeypatch, tmp_path):
    main._sessions.clear()
    monkeypatch.setattr(main, "MAX_SESSIONS", 3)
    monkeypatch.setattr(main, "KNOWLEDGE_DIR", tmp_path)
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr("app.chat.llm.chat_completion", lambda msgs: "ok")
    client = TestClient(main.app)
    # Create 4 sessions
    for i in range(4):
        client.post("/api/chat", json={"session_id": f"s{i}", "message": "hi"})
    # Oldest session s0 should be evicted
    assert "s0" not in main._sessions
    assert len(main._sessions) <= main.MAX_SESSIONS
    main._sessions.clear()


def test_api_chat_rate_limited(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "KNOWLEDGE_DIR", tmp_path)
    monkeypatch.setattr(main, "_index", None)
    monkeypatch.setattr(main, "_rate", {})
    monkeypatch.setattr("app.chat.llm.chat_completion", lambda msgs: "ok")
    monkeypatch.setattr(main.config, "get_rate_limit", lambda: 2)  # 每分钟 2 条
    client = TestClient(main.app)
    assert client.post("/api/chat", json={"session_id": "s1", "message": "a"}).status_code == 200
    assert client.post("/api/chat", json={"session_id": "s1", "message": "b"}).status_code == 200
    resp = client.post("/api/chat", json={"session_id": "s1", "message": "c"})
    assert resp.status_code == 429
    assert "频繁" in resp.json()["reply"]

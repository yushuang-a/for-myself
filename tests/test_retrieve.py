from app.retrieve import build_index, retrieve


CHUNKS = [
    {"source": "简历", "text": "我在淘宝做过三年后端开发，负责订单系统。"},
    {"source": "简历", "text": "精通 Python、Java 和 MySQL。"},
    {"source": "作品集", "text": "独立开发过一个小程序，用户量十万。"},
]


def test_retrieve_returns_relevant_chunk_first():
    index = build_index(CHUNKS)
    results = retrieve(index, "做过什么后端开发工作")
    assert results
    assert results[0]["source"] == "简历"
    assert "淘宝" in results[0]["text"]


def test_retrieve_respects_top_k():
    index = build_index(CHUNKS)
    results = retrieve(index, "Python", top_k=1)
    assert len(results) == 1


def test_retrieve_returns_empty_for_no_match():
    index = build_index(CHUNKS)
    assert retrieve(index, "zzzzzqqqqq") == []

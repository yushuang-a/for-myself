from app.chunking import split_into_chunks


def test_short_text_is_one_chunk():
    chunks = split_into_chunks("我是张三，一名全栈工程师。", source="自我介绍")
    assert len(chunks) == 1
    assert chunks[0]["source"] == "自我介绍"
    assert chunks[0]["text"] == "我是张三，一名全栈工程师。"


def test_long_text_splits_into_multiple_chunks():
    text = "这是用于测试分块功能的一段中文长文本。" * 50
    chunks = split_into_chunks(text, source="简历")
    assert len(chunks) > 1
    assert all(c["source"] == "简历" for c in chunks)
    assert all(len(c["text"]) <= 500 for c in chunks)


def test_empty_text_returns_no_chunks():
    assert split_into_chunks("   \n  ", "简历") == []


def test_oversized_single_sentence_splits_into_multiple_chunks():
    # A single sentence of 600+ chars with no sentence-ending punctuation
    text = "A" * 650
    chunks = split_into_chunks(text, source="test")
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 500 for c in chunks)

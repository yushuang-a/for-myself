from app import ingest


def test_process_materials_converts_text_and_image(tmp_path, monkeypatch):
    materials = tmp_path / "materials"
    knowledge = tmp_path / "knowledge"
    materials.mkdir()
    (materials / "自我介绍.md").write_text("我是张三，全栈工程师。", encoding="utf-8")
    (materials / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)

    monkeypatch.setattr(ingest.vision, "describe_image",
                        lambda p, prompt="": "这是项目首页截图。")
    api_keys = {"zhipu": "sk-zp", "deepseek": ""}

    assert ingest.process_materials(materials, knowledge, api_keys) == 2
    assert (knowledge / "自我介绍.md").exists()
    assert "我是张三" in (knowledge / "自我介绍.md").read_text(encoding="utf-8")
    assert "项目首页截图" in (knowledge / "shot.md").read_text(encoding="utf-8")


def test_process_materials_skips_unsupported(tmp_path):
    materials = tmp_path / "materials"
    knowledge = tmp_path / "knowledge"
    materials.mkdir()
    (materials / "notes.xyz").write_text("hi", encoding="utf-8")
    assert ingest.process_materials(materials, knowledge, {"zhipu": "", "deepseek": ""}) == 0


def test_process_materials_skips_image_without_key(tmp_path):
    materials = tmp_path / "materials"
    knowledge = tmp_path / "knowledge"
    materials.mkdir()
    (materials / "shot.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    assert ingest.process_materials(materials, knowledge, {"zhipu": "", "deepseek": ""}) == 0


def test_ingest_links_writes_files(tmp_path, monkeypatch):
    class FakeResp:
        def raise_for_status(self):
            pass
        text = "<html><body><p>hello world</p></body></html>"

    monkeypatch.setattr("requests.get", lambda url, timeout: FakeResp())
    assert ingest.ingest_links(["https://example.com"], tmp_path) == 1
    assert (tmp_path / "link_0.md").exists()
    assert "hello world" in (tmp_path / "link_0.md").read_text(encoding="utf-8")


def test_clear_knowledge_dir_removes_md_files(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "a.md").write_text("content a", encoding="utf-8")
    (knowledge / "b.md").write_text("content b", encoding="utf-8")
    # Also create a non-md file to confirm it is left alone
    (knowledge / "notes.txt").write_text("other", encoding="utf-8")
    removed = ingest.clear_knowledge_dir(knowledge)
    assert removed == 2
    assert not (knowledge / "a.md").exists()
    assert not (knowledge / "b.md").exists()
    assert (knowledge / "notes.txt").exists()

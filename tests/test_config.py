import json

from app import config


def test_load_config_returns_persona_and_contact(tmp_path, monkeypatch):
    cfg = {
        "persona": {"name": "张三", "tagline": "全栈工程师"},
        "contact": {"wechat": "zs_wechat"},
        "links": ["https://example.com"],
    }
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    assert config.load_config() == cfg


def test_load_config_defaults_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    assert config.load_config() == {
        "persona": {"name": "", "tagline": ""}, "contact": {}, "links": []
    }


def test_get_api_keys_reads_env(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")
    monkeypatch.setenv("ZHIPU_API_KEY", "sk-zp")
    assert config.get_api_keys() == {"deepseek": "sk-ds", "zhipu": "sk-zp"}


def test_get_rate_limit_default_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    assert config.get_rate_limit() == 10


def test_get_rate_limit_reads_config(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(
        '{"rate_limit": {"max_messages_per_minute": 3}}', encoding="utf-8")
    monkeypatch.setattr(config, "ROOT_DIR", tmp_path)
    assert config.get_rate_limit() == 3

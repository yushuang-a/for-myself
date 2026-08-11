"""把 materials/ 素材预处理器转为 knowledge/ 文本。"""
from pathlib import Path

from app import config, vision
from app.chunking import _clean_text

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp"}
_TEXT_EXTS = {".txt", ".md", ".markdown"}


def _extract_pdf(path: Path) -> str:
    import pdfplumber
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _extract_docx(path: Path) -> str:
    import docx
    doc = docx.Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs)


def process_materials(materials_dir: Path, knowledge_dir: Path, api_keys: dict,
                      image_prompt: str | None = None) -> int:
    """把每个素材转换为 knowledge/<文件名>.md。返回处理成功的数量。"""
    knowledge_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in sorted(materials_dir.iterdir()):
        if path.is_dir() or path.name.startswith("."):
            continue
        ext = path.suffix.lower()
        try:
            if ext == ".pdf":
                text = _extract_pdf(path)
            elif ext == ".docx":
                text = _extract_docx(path)
            elif ext in _TEXT_EXTS:
                text = path.read_text(encoding="utf-8", errors="ignore")
            elif ext in _IMAGE_EXTS:
                if not api_keys.get("zhipu"):
                    raise RuntimeError("ZHIPU_API_KEY 未设置，无法描述图片")
                text = vision.describe_image(str(path), prompt=image_prompt or "")
            else:
                continue
        except Exception as e:
            print(f"跳过 {path.name}: {e}")
            continue
        text = _clean_text(text)
        if not text:
            continue
        (knowledge_dir / f"{path.stem}.md").write_text(text, encoding="utf-8")
        written += 1
        print(f"已处理: {path.name}")
    return written


def ingest_links(links: list[str], knowledge_dir: Path) -> int:
    """抓取每个配置的链接正文存到 knowledge/。返回成功数量。"""
    import html2text
    import requests

    knowledge_dir.mkdir(parents=True, exist_ok=True)
    converter = html2text.HTML2Text()
    converter.ignore_links = True
    written = 0
    for i, url in enumerate(links):
        try:
            resp = requests.get(url, timeout=15)
            resp.raise_for_status()
            text = _clean_text(converter.handle(resp.text))
        except Exception as e:
            print(f"跳过链接 {url}: {e}")
            continue
        if not text:
            continue
        (knowledge_dir / f"link_{i}.md").write_text(text, encoding="utf-8")
        written += 1
    return written


def clear_knowledge_dir(knowledge_dir: Path) -> int:
    """Remove all *.md files from knowledge_dir. Returns count removed."""
    if not knowledge_dir.exists():
        return 0
    removed = 0
    for md in knowledge_dir.glob("*.md"):
        md.unlink()
        removed += 1
    return removed


def main() -> None:
    root = config.ROOT_DIR
    cfg = config.load_config()
    api_keys = config.get_api_keys()
    materials = root / "materials"
    knowledge = root / "knowledge"
    materials.mkdir(exist_ok=True)
    cleared = clear_knowledge_dir(knowledge)
    if cleared:
        print(f"已清理 {cleared} 个旧知识文件")
    n1 = process_materials(materials, knowledge, api_keys)
    n2 = ingest_links(cfg.get("links", []), knowledge) if cfg.get("links") else 0
    print(f"完成: 素材 {n1} 项, 链接 {n2} 项")


if __name__ == "__main__":
    main()

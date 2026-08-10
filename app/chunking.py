"""把源文本切分成检索用的分块。"""
import re


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_chunks(text: str, source: str, max_chars: int = 500) -> list[dict]:
    """按句子切分文本，每块不超过 max_chars，带来源标签。"""
    text = _clean_text(text)
    if not text:
        return []
    sentences = re.split(r"(?<=[。！？!?.])\s*", text)
    chunks, current = [], ""
    for sent in sentences:
        if len(current) + len(sent) <= max_chars:
            current += sent
        else:
            if current:
                chunks.append({"source": source, "text": current})
                current = ""
            while len(sent) > max_chars:
                chunks.append({"source": source, "text": sent[:max_chars]})
                sent = sent[max_chars:]
            current = sent
    if current:
        chunks.append({"source": source, "text": current})
    return chunks

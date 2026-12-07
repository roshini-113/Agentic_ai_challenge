import csv
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


@dataclass
class Chunk:
    id: str
    source: str
    doc_title: str
    section: str
    effective_date: str  # YYYY-MM-DD or "unknown"
    text: str            # Includes prepended context header
    raw_text: str        # Original chunk body

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DATE_PATTERN = re.compile(
    r"(?:effective(?:\s+date)?|updated|last\s+revised|date)\s*[:\-]\s*(\d{4}-\d{2}-\d{2})",
    re.IGNORECASE,
)


def extract_effective_date(text: str) -> str:
    match = DATE_PATTERN.search(text[:1000])
    if match:
        return match.group(1)
    # Fallback: look for any YYYY-MM-DD in the top header lines
    header_match = re.search(r"\b(20\d{2}-\d{2}-\d{2})\b", text[:500])
    return header_match.group(1) if header_match else "1970-01-01"


def extract_doc_title(text: str, fallback_name: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return fallback_name.replace("_", " ").replace(".md", "").title()


def fixed_size_chunks(file_path: Path, chunk_size: int = 2000, overlap: int = 200) -> list[Chunk]:
    """Baseline fixed-size chunker (Challenge 4 method) for ablation comparison."""
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []
    doc_title = extract_doc_title(raw, file_path.name)
    eff_date = extract_effective_date(raw)

    chunks: list[Chunk] = []
    start = 0
    step = max(1, chunk_size - overlap)
    idx = 0
    while start < len(raw):
        piece = raw[start : start + chunk_size]
        cid = f"{file_path.name}#fixed-{idx}"
        chunks.append(
            Chunk(
                id=cid,
                source=file_path.name,
                doc_title=doc_title,
                section="Unstructured",
                effective_date=eff_date,
                text=piece,
                raw_text=piece,
            )
        )
        if start + chunk_size >= len(raw):
            break
        start += step
        idx += 1
    return chunks


def _split_preserving_tables(section_body: str, max_chars: int = 2400) -> list[str]:
    """
    Split a section into blocks while keeping Markdown tables intact as single atomic blocks.
    """
    lines = section_body.splitlines()
    blocks: list[str] = []
    current_lines: list[str] = []
    in_table = False

    for line in lines:
        is_table_line = line.strip().startswith("|") and "|" in line.strip()[1:]
        if is_table_line and not in_table:
            if current_lines:
                blocks.append("\n".join(current_lines).strip())
                current_lines = []
            in_table = True
            current_lines.append(line)
        elif not is_table_line and in_table:
            blocks.append("\n".join(current_lines).strip())
            current_lines = [line]
            in_table = False
        else:
            current_lines.append(line)

    if current_lines:
        blocks.append("\n".join(current_lines).strip())

    blocks = [b for b in blocks if b]
    if not blocks:
        return []

    # Merge adjacent non-table blocks up to max_chars; never split a table block
    merged: list[str] = []
    buf = ""
    for block in blocks:
        is_table = block.startswith("|")
        if is_table:
            if buf:
                merged.append(buf.strip())
                buf = ""
            merged.append(block)
        else:
            if len(buf) + len(block) + 2 <= max_chars:
                buf = f"{buf}\n\n{block}".strip() if buf else block
            else:
                if buf:
                    merged.append(buf.strip())
                buf = block
    if buf:
        merged.append(buf.strip())

    return merged


def structure_aware_chunks(file_path: Path) -> list[Chunk]:
    """
    Splits on Markdown headings (#, ##, ###), keeps tables whole,
    and prepends a structured context header to every chunk.
    """
    raw = file_path.read_text(encoding="utf-8").strip()
    if not raw:
        return []

    doc_title = extract_doc_title(raw, file_path.name)
    eff_date = extract_effective_date(raw)

    sections: list[tuple[str, list[str]]] = []
    current_section = "Overview"
    current_lines: list[str] = []

    for line in raw.splitlines():
        if re.match(r"^#{1,3}\s+", line.strip()):
            if current_lines:
                sections.append((current_section, current_lines))
                current_lines = []
            current_section = re.sub(r"^#{1,3}\s+", "", line.strip())
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_lines))

    chunks: list[Chunk] = []
    chunk_idx = 0

    for sec_title, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue

        sub_blocks = _split_preserving_tables(body)
        for block in sub_blocks:
            cid = f"{file_path.name}#{chunk_idx}"
            header = (
                f"[Document: {doc_title} | File: {file_path.name} | "
                f"Section: {sec_title} | Effective Date: {eff_date}]"
            )
            full_text = f"{header}\n{block}"
            chunks.append(
                Chunk(
                    id=cid,
                    source=file_path.name,
                    doc_title=doc_title,
                    section=sec_title,
                    effective_date=eff_date,
                    text=full_text,
                    raw_text=block,
                )
            )
            chunk_idx += 1

    return chunks


def catalog_chunks(catalog_path: Path) -> list[Chunk]:
    """STRETCH: Index catalog.csv rows so exact SKU queries (e.g. MS-VLV-0200) succeed."""
    if not catalog_path.exists():
        return []

    chunks: list[Chunk] = []
    with open(catalog_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            sku = (row.get("sku") or row.get("SKU") or f"ROW-{idx}").strip()
            details = " | ".join(f"{k}: {v}" for k, v in row.items() if v is not None)
            header = f"[Document: Product Catalog | File: catalog.csv | SKU: {sku} | Effective Date: 2026-01-01]"
            chunks.append(
                Chunk(
                    id=f"catalog.csv#{sku}",
                    source="catalog.csv",
                    doc_title="Meridian Product Catalog",
                    section=f"SKU {sku}",
                    effective_date="2026-01-01",
                    text=f"{header}\n{details}",
                    raw_text=details,
                )
            )
    return chunks
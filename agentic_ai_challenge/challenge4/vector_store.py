import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*")


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "-" in tok:
            tokens.extend(tok.split("-"))
    return tokens


def _cosine_similarity(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(val * b.get(term, 0.0) for term, val in a.items())
    na = math.sqrt(sum(val * val for val in a.values()))
    nb = math.sqrt(sum(val * val for val in b.values()))
    return dot / (na * nb) if (na > 0.0 and nb > 0.0) else 0.0


class PolicyVectorStore:
    def __init__(
        self,
        db_path: Path,
        bedrock_client: Any = None,
        embed_model: str = "local-tfidf",
        collection_name: str = "meridian_policies",
    ):
        self.db_path = db_path
        self.bedrock = bedrock_client
        self.embed_model = embed_model
        self.db_path.mkdir(parents=True, exist_ok=True)
        self.store_file = self.db_path / f"{collection_name}.json"
        self.records: dict[str, dict[str, Any]] = {}
        self.idf: dict[str, float] = {}
        if self.store_file.exists():
            data = json.loads(self.store_file.read_text(encoding="utf-8"))
            self.records = data.get("records", {})
            self.idf = data.get("idf", {})

    def _save(self) -> None:
        self.store_file.write_text(
            json.dumps({"idf": self.idf, "records": self.records}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _chunk_text(self, text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            piece = text[start:end].strip()
            if piece:
                chunks.append(piece)
            start += max(1, chunk_size - overlap)
        return chunks

    def _tfidf_vector(self, tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        total = len(tokens)
        return {
            term: (count / total) * self.idf.get(term, 1.0)
            for term, count in tf.items()
        }

    def ingest_directory(self, policies_dir: Path) -> dict[str, int]:
        files = sorted(
            [p for p in policies_dir.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}]
        )
        existing_ids = set(self.records.keys())
        active_ids: set[str] = set()
        raw_chunks: list[tuple[str, str, int, str, list[str]]] = []

        for f in files:
            content = f.read_text(encoding="utf-8")
            chunks = self._chunk_text(content)
            for idx, chunk in enumerate(chunks):
                doc_id = f"{f.name}#{idx}"
                tokens = _tokenize(chunk)
                raw_chunks.append((doc_id, f.name, idx, chunk, tokens))
                active_ids.add(doc_id)

        # Compute corpus IDF weights
        n_docs = max(1, len(raw_chunks))
        df: Counter[str] = Counter()
        for _, _, _, _, tokens in raw_chunks:
            for term in set(tokens):
                df[term] += 1
        self.idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        self.records = {}
        for doc_id, source, idx, chunk, tokens in raw_chunks:
            self.records[doc_id] = {
                "id": doc_id,
                "source": source,
                "chunk_index": idx,
                "content_hash": hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:12],
                "text": chunk,
                "vector": self._tfidf_vector(tokens),
            }

        stale_ids = list(existing_ids - active_ids)
        self._save()
        return {
            "files_processed": len(files),
            "chunks_upserted": len(self.records),
            "stale_removed": len(stale_ids),
            "total_in_db": len(self.records),
        }

    def query(self, query_text: str, top_k: int = 4) -> list[dict[str, Any]]:
        if not self.records:
            return []
        q_vec = self._tfidf_vector(_tokenize(query_text))
        scored = [
            (_cosine_similarity(q_vec, rec.get("vector", {})), rec)
            for rec in self.records.values()
        ]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [
            {
                "id": rec["id"],
                "source": rec["source"],
                "similarity": round(sim, 4),
                "text": rec["text"],
            }
            for sim, rec in scored[:top_k]
        ]
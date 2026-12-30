"""Policy document parsing, clause-aware chunking, ChromaDB indexing, and verbatim-verified RAG."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import time
from typing import Any, Optional

import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings, Space
from chromadb.config import Settings as ChromaSettings
from chromadb.utils.embedding_functions import register_embedding_function
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from config import Settings, get_settings
from src.schemas import ClaimExtraction, RetrievedClause, SQLVerificationResult


CLAUSE_HEADER_RE = re.compile(r"(?m)^\[CLAUSE\s+([A-Z]+-\d+(?:\.\d+)?)\]\s*(.+?)\s*$")
POLICY_DOC_RE = re.compile(r"Policy Doc:\s*([A-Z0-9_-]+)")
WORD_RE = re.compile(r"[a-z0-9_.-]+")

INSURANCE_SYNONYMS: dict[str, str] = {
    "bac": "intoxication alcohol liquor dui M-3.1",
    "drunk": "intoxication alcohol liquor dui bac M-3.1",
    "alcohol": "intoxication liquor dui bac M-3.1",
    "dui": "intoxication liquor alcohol bac M-3.1",
    "flood": "hydrostatic water engine_protect floodwater M-2.2",
    "flooded": "hydrostatic water engine_protect floodwater M-2.2",
    "hydrostatic": "flood water engine_protect cranking M-2.2",
    "crank": "hydrostatic flood engine_protect M-2.2",
    "cranked": "hydrostatic flood engine_protect M-2.2",
    "unlicensed": "license invalid driving M-3.2",
    "expired": "lapsed inactive outside dates M-1.2",
    "lapsed": "inactive expired outside dates M-1.2",
    "theft": "burglary stolen fir police M-1.1 M-4.1",
    "stolen": "theft burglary fir police M-1.1 M-4.1",
    "windshield": "glass breakage zero_dep M-2.1",
    "collision": "accidental external collision damage M-1.1",
    "bumper": "accidental external collision damage M-1.1",
    "dent": "accidental external collision damage M-1.1",
    "mirror": "accidental external collision damage M-1.1",
    "pillar": "accidental external collision damage M-1.1",
    "ev": "electric battery ev_battery_shield E-1.1",
    "battery": "ev_battery_shield traction surge electric E-1.1",
    "cataract": "specified 24 months continuous H-2.2",
    "hernia": "specified 24 months continuous H-2.2",
    "pneumonia": "illness hospitalization 30 days waiting H-2.1 H-1.1",
    "fever": "illness hospitalization 30 days waiting H-2.1 H-1.1",
    "dengue": "illness hospitalization 30 days waiting H-2.1 H-1.1",
    "appendicitis": "hospitalization surgery inpatient H-1.1 H-5.1",
    "fracture": "accidental external emergency waived 30-day H-2.1 H-1.1",
    "fall": "accidental external emergency waived 30-day H-2.1 H-1.1",
    "consumables": "gloves kit toiletries sanitary non-medical H-3.1",
    "gloves": "consumables non-medical H-3.1",
    "cosmetic": "aesthetic excluded H-3.1",
    "pre-existing": "ped 36 months continuous H-2.3",
    "ped": "pre-existing 36 months continuous H-2.3",
    "diabetes": "pre-existing ped 36 months H-2.3",
    "hypertension": "pre-existing ped 36 months H-2.3",
    "repeat": "high frequency 3 claims 12 months E-1.2 M-5.1 H-5.1",
}


def _expand_insurance_text(text: str) -> str:
    tokens = WORD_RE.findall(text.lower())
    extra = [INSURANCE_SYNONYMS[t] for t in tokens if t in INSURANCE_SYNONYMS]
    return f"{text} {' '.join(extra)}" if extra else text


@register_embedding_function
class LocalHashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Zero-network deterministic 512-dim L2-normalized embedding function for ChromaDB."""

    def __init__(self, n_features: int = 512) -> None:
        self.n_features = int(n_features)
        self._vectorizer = HashingVectorizer(
            n_features=self.n_features,
            ngram_range=(1, 2),
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )

    @staticmethod
    def name() -> str:
        return "claimguard_local_hash"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"n_features": self.n_features}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalHashEmbeddingFunction":
        return LocalHashEmbeddingFunction(n_features=int(config.get("n_features", 512)))

    def __call__(self, input: Documents) -> Embeddings:
        texts = [_expand_insurance_text(str(doc)) for doc in input]
        if not texts:
            return []
        mat = self._vectorizer.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        return (mat / norms).tolist()

    def embed_query(self, input: Documents) -> Embeddings:
        return self.__call__(input)


@register_embedding_function
class LangChainEmbeddingAdapter(EmbeddingFunction[Documents]):
    """Adapts Gemini or OpenAI embeddings to ChromaDB's EmbeddingFunction protocol."""

    def __init__(self, provider: str, model_name: str, api_key: str = "") -> None:
        self.provider = provider
        self.model_name = model_name
        self.api_key = api_key
        if provider == "gemini":
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            self._backend = GoogleGenerativeAIEmbeddings(model=model_name, google_api_key=api_key)
        elif provider == "openai":
            from langchain_openai import OpenAIEmbeddings

            self._backend = OpenAIEmbeddings(model=model_name, api_key=api_key)
        else:
            raise ValueError(f"Unsupported cloud embedding provider: {provider}")

    @staticmethod
    def name() -> str:
        return "claimguard_langchain_adapter"

    def default_space(self) -> Space:
        return "cosine"

    def get_config(self) -> dict[str, Any]:
        return {"provider": self.provider, "model_name": self.model_name}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LangChainEmbeddingAdapter":
        cfg = get_settings()
        provider = str(config.get("provider", "gemini"))
        key = cfg.google_api_key if provider == "gemini" else cfg.openai_api_key
        return LangChainEmbeddingAdapter(provider=provider, model_name=str(config.get("model_name", "")), api_key=key)

    def __call__(self, input: Documents) -> Embeddings:
        docs = [str(x) for x in input]
        return self._backend.embed_documents(docs) if docs else []

    def embed_query(self, input: Documents) -> Embeddings:
        docs = [str(x) for x in input]
        return [self._backend.embed_query(d) for d in docs] if docs else []


@dataclass
class PolicyChunk:
    """Single clause-grounded document chunk for ChromaDB indexing."""

    chunk_id: str
    clause_id: str
    policy_doc: str
    section_title: str
    policy_line: str
    source_file: str
    text: str


def extract_text_from_file(file_path: Path) -> str:
    """Extract normalized plain text from PDF, TXT, or Markdown policy documents."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        try:
            import pymupdf

            pages: list[str] = []
            with pymupdf.open(str(file_path)) as doc:
                for page in doc:
                    pages.append(page.get_text("text"))
            text = "\n".join(pages)
            if text.strip():
                return text
        except Exception:
            pass
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        return "\n".join((p.extract_text() or "") for p in reader.pages)

    return file_path.read_text(encoding="utf-8")


def _infer_policy_line(clause_id: str, doc_code: str, source_name: str) -> str:
    cid = clause_id.upper()
    if cid.startswith("M-") or cid == "E-1.1":
        return "MOTOR"
    if cid.startswith("H-"):
        return "HEALTH"
    if cid == "E-1.2":
        return "GENERAL"
    hint = f"{doc_code} {source_name}".upper()
    if "MOT" in hint or "MOTOR" in hint:
        return "MOTOR"
    if "HLT" in hint or "HEALTH" in hint:
        return "HEALTH"
    return "GENERAL"


def _split_long_clause(text: str, prefix: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    step = max(200, chunk_size - overlap)
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        part = text[start:end].strip()
        if start > 0 and not part.startswith("[CLAUSE"):
            part = f"{prefix}\n{part}"
        chunks.append(part)
        if end >= len(text):
            break
        start += step
    return chunks


def chunk_policy_document(
    file_path: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> list[PolicyChunk]:
    """Split a policy PDF/TXT/MD file into clause-aware chunks preserving metadata."""
    cleaned = re.sub(r"\r\n?", "\n", extract_text_from_file(file_path)).strip()
    doc_match = POLICY_DOC_RE.search(cleaned)
    default_doc = doc_match.group(1) if doc_match else file_path.stem.upper()
    matches = list(CLAUSE_HEADER_RE.finditer(cleaned))
    chunks: list[PolicyChunk] = []

    if not matches:
        for idx, sub in enumerate(_split_long_clause(cleaned, f"[DOC {file_path.stem}]", chunk_size, chunk_overlap)):
            cid = f"SEC-{idx + 1}"
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{file_path.stem}__{cid}__{idx}",
                    clause_id=cid,
                    policy_doc=default_doc,
                    section_title=file_path.stem.replace("_", " ").title(),
                    policy_line=_infer_policy_line(cid, default_doc, file_path.name),
                    source_file=file_path.name,
                    text=sub,
                )
            )
        return chunks

    for idx, match in enumerate(matches):
        clause_id = match.group(1).strip().upper()
        section_title = re.sub(r"\s+", " ", match.group(2)).strip()
        start = match.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(cleaned)
        block = re.sub(r"\n{3,}", "\n\n", cleaned[start:end]).strip()
        block_doc = POLICY_DOC_RE.search(block)
        policy_doc = block_doc.group(1) if block_doc else default_doc
        policy_line = _infer_policy_line(clause_id, policy_doc, file_path.name)
        prefix = f"[CLAUSE {clause_id}] {section_title}"

        for sub_idx, sub in enumerate(_split_long_clause(block, prefix, chunk_size, chunk_overlap)):
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{file_path.stem}__{clause_id}__{sub_idx}",
                    clause_id=clause_id,
                    policy_doc=policy_doc,
                    section_title=section_title,
                    policy_line=policy_line,
                    source_file=file_path.name,
                    text=sub,
                )
            )
    return chunks


FLAG_CLAUSE_AFFINITY: dict[str, list[str]] = {
    "POLICY_NOT_FOUND": ["M-1.2", "H-1.1"],
    "POLICY_STATUS_EXPIRED": ["M-1.2", "H-1.1"],
    "POLICY_STATUS_LAPSED": ["M-1.2", "H-1.1"],
    "POLICY_STATUS_CANCELLED": ["M-1.2", "H-1.1"],
    "OUTSIDE_POLICY_DATES": ["M-1.2", "H-1.1"],
    "DUI_INTOXICATION_EXCLUDED": ["M-3.1"],
    "UNLICENSED_DRIVER_EXCLUDED": ["M-3.2"],
    "HYDROSTATIC_NO_ENGINE_PROTECT": ["M-2.2"],
    "HIGH_FREQUENCY_CLAIMS": ["E-1.2", "M-5.1", "H-5.1"],
    "HIGH_VALUE_GT_50K": ["M-5.1", "H-5.1"],
    "INITIAL_30D_WAITING_PERIOD": ["H-2.1"],
    "ACCIDENT_30D_WAIT_WAIVED": ["H-2.1"],
    "SPECIFIED_24M_WAITING_PERIOD": ["H-2.2"],
    "PED_36M_WAITING_PERIOD": ["H-2.3"],
    "CONSUMABLES_OR_COSMETIC_EXCLUDED": ["H-3.1"],
}


def resolve_embedding_function(
    provider: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> tuple[EmbeddingFunction[Documents], str]:
    """Instantiate configured ChromaDB embedding function."""
    cfg = settings or get_settings()
    chosen = (provider or cfg.embedding_provider or "local").strip().lower()
    if chosen == "gemini" and cfg.google_api_key:
        return LangChainEmbeddingAdapter("gemini", cfg.gemini_embedding_model, cfg.google_api_key), "gemini"
    if chosen == "openai" and cfg.openai_api_key:
        return LangChainEmbeddingAdapter("openai", cfg.openai_embedding_model, cfg.openai_api_key), "openai"
    if chosen == "onnx":
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        return DefaultEmbeddingFunction(), "onnx"
    return LocalHashEmbeddingFunction(), "local"


def verify_verbatim_quote(
    clause_id: str,
    verbatim_quote: str,
    retrieved_clauses: list[RetrievedClause],
) -> bool:
    """Verify strictly that `clause_id` was retrieved and `verbatim_quote` exists verbatim in its chunk."""
    cid = (clause_id or "").strip().upper()
    quote_norm = re.sub(r"\s+", " ", (verbatim_quote or "")).strip()
    if not cid or cid == "NONE" or len(quote_norm) < 15:
        return False
    for chunk in retrieved_clauses:
        if chunk.clause_id.upper() == cid:
            chunk_norm = re.sub(r"\s+", " ", chunk.text).strip()
            if quote_norm in chunk_norm:
                return True
    return False


class PolicyRAG:
    """ChromaDB-backed policy wording indexer and hybrid clause retriever."""

    def __init__(
        self,
        persist_dir: Path | str | None = None,
        collection_name: str | None = None,
        embedding_provider: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.persist_dir = Path(persist_dir) if persist_dir else self.settings.chroma_persist_dir
        self.collection_name = collection_name or self.settings.chroma_collection_name
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.embedding_provider_override = embedding_provider
        self._ef, self._ef_name = resolve_embedding_function(provider=embedding_provider, settings=self.settings)

    def _get_or_create_collection(self, reset: bool = False):
        if reset:
            try:
                self.client.delete_collection(name=self.collection_name)
            except Exception:
                pass
            return self.client.create_collection(
                name=self.collection_name,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine", "embedding_provider": self._ef_name},
            )
        try:
            existing = self.client.get_collection(name=self.collection_name)
            indexed_provider = (existing.metadata or {}).get("embedding_provider")
            if indexed_provider and not self.embedding_provider_override and indexed_provider != self._ef_name:
                self._ef, self._ef_name = resolve_embedding_function(
                    provider=str(indexed_provider), settings=self.settings
                )
            return self.client.get_collection(name=self.collection_name, embedding_function=self._ef)
        except Exception:
            return self.client.get_or_create_collection(
                name=self.collection_name,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine", "embedding_provider": self._ef_name},
            )

    def count_chunks(self) -> int:
        try:
            return int(self._get_or_create_collection(reset=False).count())
        except Exception:
            return 0

    def index_directory(self, policies_dir: Path | str | None = None, reset: bool = True) -> dict[str, Any]:
        """Index all PDF/TXT/MD policy files under data/policies/ into ChromaDB."""
        target_dir = Path(policies_dir) if policies_dir else self.settings.policies_dir
        if not target_dir.exists():
            raise FileNotFoundError(f"Policies directory not found: {target_dir}")
        files = sorted(p for p in target_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pdf", ".txt", ".md"})
        if not files:
            raise FileNotFoundError(f"No policy documents found in {target_dir}")

        chunks: list[PolicyChunk] = []
        for f in files:
            chunks.extend(
                chunk_policy_document(
                    f,
                    chunk_size=self.settings.rag_chunk_size,
                    chunk_overlap=self.settings.rag_chunk_overlap,
                )
            )
        col = self._get_or_create_collection(reset=reset)
        col.upsert(
            ids=[c.chunk_id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[
                {
                    "clause_id": c.clause_id,
                    "policy_doc": c.policy_doc,
                    "section_title": c.section_title,
                    "policy_line": c.policy_line,
                    "source_file": c.source_file,
                }
                for c in chunks
            ],
        )
        return {
            "files_indexed": [f.name for f in files],
            "chunks_indexed": len(chunks),
            "unique_clauses": len({c.clause_id for c in chunks}),
            "embedding_provider": self._ef_name,
            "persist_dir": str(self.persist_dir),
        }

    def ensure_indexed(self, policies_dir: Path | str | None = None) -> None:
        if self.count_chunks() == 0:
            self.index_directory(policies_dir=policies_dir, reset=True)

    def query_clauses(
        self,
        query_text: str,
        policy_line: Optional[str] = None,
        top_k: int = 4,
    ) -> list[RetrievedClause]:
        """Direct semantic search against indexed policy clauses."""
        self.ensure_indexed()
        col = self._get_or_create_collection(reset=False)
        n_total = max(1, col.count())
        where_filter = {"policy_line": {"$in": [policy_line.upper(), "GENERAL"]}} if policy_line else None
        try:
            raw = col.query(
                query_texts=[query_text],
                n_results=min(max(top_k * 2, 6), n_total),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            raw = col.query(
                query_texts=[query_text],
                n_results=min(max(top_k * 2, 6), n_total),
                include=["documents", "metadatas", "distances"],
            )

        q_tokens = set(WORD_RE.findall(_expand_insurance_text(query_text)))
        best: dict[str, RetrievedClause] = {}
        for cid, txt, meta, dist in zip(
            (raw.get("ids") or [[]])[0],
            (raw.get("documents") or [[]])[0],
            (raw.get("metadatas") or [[]])[0],
            (raw.get("distances") or [[]])[0],
        ):
            clause_id = str((meta or {}).get("clause_id", "UNKNOWN"))
            vec_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            doc_tokens = set(WORD_RE.findall(txt.lower()))
            lex = len(q_tokens & doc_tokens) / max(1, min(len(q_tokens), 12))
            score = round(min(1.0, 0.72 * vec_sim + 0.28 * min(1.0, lex)), 4)
            prev = best.get(clause_id)
            if prev is None or score > prev.relevance_score:
                best[clause_id] = RetrievedClause(
                    clause_id=clause_id,
                    policy_doc=str((meta or {}).get("policy_doc", "")),
                    section_title=str((meta or {}).get("section_title", "")),
                    policy_line=str((meta or {}).get("policy_line", "GENERAL")),
                    text=txt.strip(),
                    relevance_score=score,
                    source_file=str((meta or {}).get("source_file", "")),
                    chunk_id=str(cid),
                )
        return sorted(best.values(), key=lambda x: x.relevance_score, reverse=True)[:top_k]

    def retrieve_for_extraction(
        self,
        extraction: ClaimExtraction,
        verification: SQLVerificationResult,
        top_k: int | None = None,
    ) -> tuple[list[RetrievedClause], list[str], float]:
        """Multi-query ChromaDB retrieval tuned to claim type, narrative, and deterministic flags."""
        t0 = time.perf_counter()
        self.ensure_indexed()
        k = top_k or self.settings.rag_top_k
        col = self._get_or_create_collection(reset=False)
        n_total = max(1, col.count())

        affinities: set[str] = set()
        flag_words: list[str] = []
        for flag in verification.deterministic_flags:
            flag_words.append(flag.replace("_", " ").lower())
            affinities.update(FLAG_CLAUSE_AFFINITY.get(flag, []))

        q1 = f"{extraction.policy_line} {extraction.incident_type.replace('_', ' ')}: {extraction.description}"
        q2 = (
            f"{extraction.policy_line} exclusions waiting period eligibility: "
            + (" ".join(flag_words) if flag_words else "active policy coverage perils")
        )
        queries = [q1, q2]

        # Do NOT force affinity boost when incident is flagged as AMBIGUOUS_UNSUPPORTED
        is_ambiguous = "AMBIGUOUS" in extraction.incident_type.upper()
        if not is_ambiguous:
            inc = extraction.incident_type.upper()
            if "COLLISION" in inc:
                affinities.update({"M-1.1", "M-4.1"})
            elif "THEFT" in inc:
                affinities.update({"M-1.1", "M-4.1"})
            elif "WINDSHIELD" in inc:
                affinities.update({"M-2.1", "M-1.1"})
            elif "EV_BATTERY" in inc:
                affinities.update({"E-1.1", "M-1.1"})
            elif "HOSPITALIZATION" in inc:
                affinities.update({"H-1.1", "H-4.1"})
            elif "ACCIDENT" in inc:
                affinities.update({"H-1.1", "H-2.1"})

        where_filter = {"policy_line": {"$in": [extraction.policy_line, "GENERAL"]}}
        try:
            raw = col.query(
                query_texts=queries,
                n_results=min(max(k * 2, 8), n_total),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception:
            raw = col.query(
                query_texts=queries,
                n_results=min(max(k * 2, 8), n_total),
                include=["documents", "metadatas", "distances"],
            )

        merged_tokens = set(WORD_RE.findall(_expand_insurance_text(" ".join(queries))))
        best: dict[str, RetrievedClause] = {}
        for q_idx in range(len(queries)):
            for cid, txt, meta, dist in zip(
                (raw.get("ids") or [])[q_idx],
                (raw.get("documents") or [])[q_idx],
                (raw.get("metadatas") or [])[q_idx],
                (raw.get("distances") or [])[q_idx],
            ):
                clause_id = str((meta or {}).get("clause_id", "UNKNOWN"))
                vec_sim = max(0.0, min(1.0, 1.0 - float(dist)))
                doc_tokens = set(WORD_RE.findall(txt.lower()))
                lex = len(merged_tokens & doc_tokens) / max(1, min(len(merged_tokens), 16))
                boost = 0.0 if is_ambiguous else (0.25 if clause_id in affinities else 0.0)
                score = round(min(1.0, 0.58 * vec_sim + 0.22 * min(1.0, lex) + boost), 4)
                prev = best.get(clause_id)
                if prev is None or score > prev.relevance_score:
                    best[clause_id] = RetrievedClause(
                        clause_id=clause_id,
                        policy_doc=str((meta or {}).get("policy_doc", "")),
                        section_title=str((meta or {}).get("section_title", "")),
                        policy_line=str((meta or {}).get("policy_line", "GENERAL")),
                        text=txt.strip(),
                        relevance_score=score,
                        source_file=str((meta or {}).get("source_file", "")),
                        chunk_id=str(cid),
                    )

        ranked = sorted(best.values(), key=lambda x: x.relevance_score, reverse=True)[:k]
        return ranked, queries, round((time.perf_counter() - t0) * 1000.0, 2)

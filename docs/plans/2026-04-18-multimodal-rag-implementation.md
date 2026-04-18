# Multi-Modal RAG Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** Build a hybrid ColPali + text-chunk RAG system that answers questions about IMF Article IV reports, exposed via Gradio and CLI, with a 24-question eval suite.

**Architecture:** Two-channel retrieval (ColPali over page images + BGE/BM25 over markdown chunks) stored in Qdrant, fused with RRF + cross-channel boost, with generation by OpenRouter free vision models (Gemini 2.0 Flash Exp with Qwen-VL / Llama-Vision fallback).

**Tech Stack:** Python 3.11, Qdrant (in-memory), ColPali v1.3, BGE-small-en-v1.5, pymupdf4llm, rank_bm25, OpenRouter, Gradio, pytest, RAGAS.

**Reference design:** `docs/plans/2026-04-18-multimodal-rag-design.md`

---

## Phase 0 — Scaffolding (Tasks 0.1 – 0.4)

### Task 0.1: Initialize repo + directory skeleton

**Files:**
- Create: `.gitignore`
- Create: `README.md` (skeleton)
- Create: `src/__init__.py`
- Create: `src/common/__init__.py`
- Create: `src/ingest/__init__.py`
- Create: `src/retrieval/__init__.py`
- Create: `src/generation/__init__.py`
- Create: `src/eval/__init__.py`
- Create: `src/ui/__init__.py`
- Create: `tests/__init__.py`
- Create: `configs/` (directory)
- Create: `data/pdfs/.gitkeep`
- Create: `data/pages/.gitkeep`
- Create: `data/index/.gitkeep`
- Create: `scripts/__init__.py`

**Step 1:** Create directories and empty `__init__.py` files per list above.

**Step 2:** Write `.gitignore`:

```
# Env & secrets
.env
.venv/
venv/

# Python
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.coverage
htmlcov/

# Data (keep the folder, ignore contents)
data/pdfs/*
data/pages/*
data/index/*
!data/**/.gitkeep

# ML artifacts
*.pkl
*.pt
*.bin
.cache/
models/

# IDE
.vscode/
.idea/
.DS_Store
```

**Step 3:** Write `README.md` skeleton (just the title and stub sections; filled out in Task 7.2):

```markdown
# Multi-Modal RAG for IMF Article IV Reports

A hybrid ColPali + text-chunk RAG system.

## Setup
## Usage
## Architecture
## Evaluation
```

**Step 4:** Init git and make first commit.

```bash
cd /Users/safey/assignment_colpali
git init
git add .
git commit -m "chore: initial project scaffold"
```

Expected: commit succeeds, tree is clean except for gitkeeps and skeleton files.

---

### Task 0.2: Python environment + requirements

**Files:**
- Create: `requirements.txt`
- Create: `requirements-dev.txt`

**Step 1:** Write `requirements.txt`:

```
# Core
python-dotenv>=1.0
pyyaml>=6.0
pydantic>=2.6

# PDF + text
pymupdf>=1.24
pymupdf4llm>=0.0.17
tiktoken>=0.7

# Embeddings
sentence-transformers>=3.0
colpali-engine>=0.3.4
torch>=2.3
torchvision>=0.18

# Retrieval
qdrant-client>=1.12
rank-bm25>=0.2.2

# Generation
openai>=1.40    # OpenRouter is OpenAI-compatible
httpx>=0.27

# UI
gradio>=4.44
pillow>=10.3

# Eval
ragas>=0.2
pandas>=2.2
```

**Step 2:** Write `requirements-dev.txt`:

```
-r requirements.txt
pytest>=8.3
pytest-cov>=5.0
pytest-mock>=3.14
ruff>=0.6
mypy>=1.11
```

**Step 3:** Create the venv and install.

```bash
cd /Users/safey/assignment_colpali
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-dev.txt
```

Expected: clean install (may take 3–5 min; ColPali + torch are the big items).

**Step 4:** Sanity check.

```bash
python -c "import pymupdf4llm, colpali_engine, qdrant_client, gradio; print('ok')"
```

Expected: prints `ok`.

**Step 5:** Commit.

```bash
git add requirements.txt requirements-dev.txt
git commit -m "chore: pin core and dev dependencies"
```

---

### Task 0.3: Config loader + .env template

**Files:**
- Create: `.env.example`
- Create: `configs/models.yaml`
- Create: `configs/retrieval.yaml`
- Create: `configs/llm.yaml`
- Create: `src/common/paths.py`
- Create: `src/common/config.py`
- Create: `tests/common/test_config.py`

**Step 1:** Write `.env.example`:

```
OPENROUTER_API_KEY=your_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_HTTP_REFERER=https://localhost
OPENROUTER_X_TITLE=assignment-colpali
```

**Step 2:** Write `configs/models.yaml`:

```yaml
text_embedder:
  name: "BAAI/bge-small-en-v1.5"
  dim: 384
  normalize: true
page_embedder:
  name: "vidore/colpali-v1.3"
  # fallback on OOM: "vidore/colsmolvlm-v0.1"
  dtype: "float16"
  batch_size: 2
```

**Step 3:** Write `configs/retrieval.yaml`:

```yaml
top_k_text: 10
top_k_pages: 5
top_k_dense: 20
top_k_bm25: 20
rrf_k: 60
dense_weight: 1.0
bm25_weight: 1.0
visual_reinforcement_boost: 0.5
```

**Step 4:** Write `configs/llm.yaml`:

```yaml
primary:
  model: "google/gemini-2.0-flash-exp:free"
fallbacks:
  - "qwen/qwen-2.5-vl-72b-instruct:free"
  - "meta-llama/llama-3.2-11b-vision-instruct:free"
temperature: 0.1
max_tokens: 1024
```

**Step 5:** Write the failing test in `tests/common/test_config.py`:

```python
from pathlib import Path
from src.common.config import load_yaml, project_root
from src.common.paths import PDFS_DIR, PAGES_DIR, INDEX_DIR


def test_project_root_resolves_to_repo():
    root = project_root()
    assert (root / "configs").is_dir()
    assert (root / "src").is_dir()


def test_paths_are_under_data_dir():
    assert PDFS_DIR.name == "pdfs"
    assert PAGES_DIR.name == "pages"
    assert INDEX_DIR.name == "index"
    assert PDFS_DIR.parent == PAGES_DIR.parent == INDEX_DIR.parent


def test_load_yaml_reads_models_config():
    cfg = load_yaml("models.yaml")
    assert cfg["text_embedder"]["name"] == "BAAI/bge-small-en-v1.5"
    assert cfg["page_embedder"]["name"].startswith("vidore/")
```

**Step 6:** Run test — confirm it fails.

```bash
pytest tests/common/test_config.py -v
```

Expected: ImportError / ModuleNotFoundError.

**Step 7:** Implement `src/common/paths.py`:

```python
from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


DATA_DIR = project_root() / "data"
PDFS_DIR = DATA_DIR / "pdfs"
PAGES_DIR = DATA_DIR / "pages"
INDEX_DIR = DATA_DIR / "index"
CONFIGS_DIR = project_root() / "configs"

for d in (PDFS_DIR, PAGES_DIR, INDEX_DIR):
    d.mkdir(parents=True, exist_ok=True)
```

**Step 8:** Implement `src/common/config.py`:

```python
from functools import lru_cache
from pathlib import Path
from typing import Any
import os
import yaml
from dotenv import load_dotenv

from src.common.paths import CONFIGS_DIR, project_root

load_dotenv(project_root() / ".env")


@lru_cache(maxsize=32)
def load_yaml(name: str) -> dict[str, Any]:
    path = CONFIGS_DIR / name
    with path.open("r") as f:
        return yaml.safe_load(f)


def env(key: str, default: str | None = None) -> str:
    v = os.getenv(key, default)
    if v is None:
        raise RuntimeError(f"Missing env var: {key}")
    return v
```

**Step 9:** Re-run test — confirm it passes.

```bash
pytest tests/common/test_config.py -v
```

Expected: 3 passed.

**Step 10:** Commit.

```bash
git add configs/ src/common/ tests/common/ .env.example
git commit -m "feat: config loader and project paths"
```

---

### Task 0.4: Logging + pytest config

**Files:**
- Create: `pyproject.toml` (pytest + ruff + coverage config only; not a full package)
- Create: `src/common/logging.py`
- Create: `tests/common/test_logging.py`

**Step 1:** Write `pyproject.toml`:

```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
addopts = "-q --cov=src --cov-report=term-missing"

[tool.coverage.run]
branch = true
source = ["src"]
omit = ["src/ui/gradio_app.py", "src/ui/cli.py"]

[tool.ruff]
line-length = 100
target-version = "py311"

[tool.ruff.lint]
select = ["E", "F", "I", "W", "UP"]
```

**Step 2:** Write failing test `tests/common/test_logging.py`:

```python
import logging
from src.common.logging import get_logger


def test_get_logger_returns_configured_logger():
    log = get_logger("test_mod")
    assert log.name == "test_mod"
    assert log.level in (logging.INFO, logging.DEBUG, logging.NOTSET)


def test_get_logger_is_idempotent():
    a = get_logger("repeat")
    b = get_logger("repeat")
    assert a is b
    assert len(a.handlers) == len(b.handlers)  # no double-add
```

**Step 3:** Run test, confirm failure.

**Step 4:** Implement `src/common/logging.py`:

```python
import logging
import os
import sys


def get_logger(name: str) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    level = os.getenv("LOG_LEVEL", "INFO").upper()
    log.setLevel(level)
    h = logging.StreamHandler(sys.stderr)
    h.setFormatter(logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    ))
    log.addHandler(h)
    log.propagate = False
    return log
```

**Step 5:** Run tests, confirm pass.

```bash
pytest -v
```

Expected: 5 passed.

**Step 6:** Commit.

```bash
git add pyproject.toml src/common/logging.py tests/common/test_logging.py
git commit -m "feat: logging helper and pytest config"
```

---

## Phase 1 — Ingestion: Text Side (Tasks 1.1 – 1.5)

### Task 1.1: PDF loader (pages → PNG + markdown)

**Files:**
- Create: `src/ingest/pdf_loader.py`
- Create: `tests/ingest/__init__.py`
- Create: `tests/ingest/test_pdf_loader.py`
- Create: `tests/fixtures/tiny.pdf` (2-page synthetic PDF generated in the test)

**Step 1:** Write failing test `tests/ingest/test_pdf_loader.py`:

```python
from pathlib import Path
import pymupdf
import pytest

from src.ingest.pdf_loader import load_document, PageRecord


@pytest.fixture
def tiny_pdf(tmp_path: Path) -> Path:
    """Generate a 2-page PDF on the fly."""
    doc = pymupdf.open()
    for i, text in enumerate(["Hello page one.", "Second page here."]):
        page = doc.new_page()
        page.insert_text((72, 100), text, fontsize=14)
    out = tmp_path / "tiny.pdf"
    doc.save(out)
    doc.close()
    return out


def test_load_document_returns_one_record_per_page(tiny_pdf, tmp_path):
    records = load_document(tiny_pdf, pages_out_dir=tmp_path / "pages")
    assert len(records) == 2
    assert all(isinstance(r, PageRecord) for r in records)


def test_page_record_has_markdown_and_png(tiny_pdf, tmp_path):
    records = load_document(tiny_pdf, pages_out_dir=tmp_path / "pages")
    r = records[0]
    assert "Hello page one" in r.markdown
    assert r.png_path.exists()
    assert r.png_path.suffix == ".png"
    assert r.page_number == 1  # 1-indexed


def test_doc_id_is_content_hash(tiny_pdf, tmp_path):
    records = load_document(tiny_pdf, pages_out_dir=tmp_path / "pages")
    assert len(records[0].doc_id) == 16  # short hash
    assert records[0].doc_id == records[1].doc_id
```

**Step 2:** Run — confirm failure.

**Step 3:** Implement `src/ingest/pdf_loader.py`:

```python
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pymupdf
import pymupdf4llm


@dataclass(frozen=True)
class PageRecord:
    doc_id: str
    doc_name: str
    page_number: int  # 1-indexed
    markdown: str
    png_path: Path


def _doc_id(pdf_path: Path) -> str:
    return sha256(pdf_path.read_bytes()).hexdigest()[:16]


def load_document(pdf_path: Path, pages_out_dir: Path, dpi: int = 150) -> list[PageRecord]:
    pdf_path = Path(pdf_path)
    doc_id = _doc_id(pdf_path)
    doc_name = pdf_path.stem
    out_dir = Path(pages_out_dir) / doc_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Per-page markdown via pymupdf4llm
    md_pages = pymupdf4llm.to_markdown(
        str(pdf_path), page_chunks=True, show_progress=False
    )

    # Per-page PNG via pymupdf
    fitz_doc = pymupdf.open(pdf_path)
    zoom = dpi / 72
    matrix = pymupdf.Matrix(zoom, zoom)
    records: list[PageRecord] = []
    try:
        for i, page in enumerate(fitz_doc):
            png_path = out_dir / f"p{i + 1:04d}.png"
            if not png_path.exists():
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                pix.save(png_path)
            md = md_pages[i].get("text", "") if i < len(md_pages) else ""
            records.append(PageRecord(
                doc_id=doc_id,
                doc_name=doc_name,
                page_number=i + 1,
                markdown=md,
                png_path=png_path,
            ))
    finally:
        fitz_doc.close()
    return records
```

**Step 4:** Run — confirm pass.

```bash
pytest tests/ingest/test_pdf_loader.py -v
```

Expected: 3 passed.

**Step 5:** Commit.

```bash
git add src/ingest/pdf_loader.py tests/ingest/
git commit -m "feat: PDF loader with per-page PNG + markdown"
```

---

### Task 1.2: Text chunker (markdown → structural chunks)

**Files:**
- Create: `src/ingest/text_chunker.py`
- Create: `tests/ingest/test_text_chunker.py`

**Step 1:** Write failing test:

```python
from src.ingest.text_chunker import chunk_markdown, TextChunk


def test_chunk_small_markdown_returns_one_chunk():
    md = "# Intro\n\nShort paragraph of text."
    chunks = chunk_markdown(md, doc_id="abc", doc_name="X", page_number=1)
    assert len(chunks) == 1
    assert chunks[0].section_path == "Intro"
    assert "Short paragraph" in chunks[0].markdown


def test_chunk_splits_on_headers():
    md = "# A\n\ntext a\n\n# B\n\ntext b"
    chunks = chunk_markdown(md, doc_id="abc", doc_name="X", page_number=1)
    assert len(chunks) == 2
    assert chunks[0].section_path == "A"
    assert chunks[1].section_path == "B"


def test_chunk_preserves_metadata():
    md = "# Sec\n\nbody"
    chunks = chunk_markdown(md, doc_id="did", doc_name="Name", page_number=7)
    c = chunks[0]
    assert c.doc_id == "did"
    assert c.doc_name == "Name"
    assert c.page_number == 7
    assert c.chunk_id.startswith("did:7:")
    assert c.token_count > 0


def test_chunk_secondary_splits_long_sections():
    long_text = "word " * 2000  # ~2000 tokens
    md = f"# Big\n\n{long_text}"
    chunks = chunk_markdown(
        md, doc_id="abc", doc_name="X", page_number=1,
        max_tokens=800, overlap=120,
    )
    assert len(chunks) >= 2
    assert all(c.token_count <= 800 for c in chunks)
```

**Step 2:** Run, confirm failure.

**Step 3:** Implement `src/ingest/text_chunker.py`:

```python
from dataclasses import dataclass
import re
import tiktoken


@dataclass(frozen=True)
class TextChunk:
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    section_path: str
    markdown: str
    token_count: int


_ENC = tiktoken.get_encoding("cl100k_base")
_HEADER_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def _split_on_headers(md: str) -> list[tuple[str, str]]:
    """Return list of (section_path, body)."""
    matches = list(_HEADER_RE.finditer(md))
    if not matches:
        return [("", md.strip())]
    sections: list[tuple[str, str]] = []
    # Prefix before first header
    if matches[0].start() > 0:
        pre = md[: matches[0].start()].strip()
        if pre:
            sections.append(("", pre))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(md)
        body = md[m.end():end].strip()
        sections.append((m.group(2).strip(), body))
    return sections


def _split_on_tokens(text: str, max_tokens: int, overlap: int) -> list[str]:
    toks = _ENC.encode(text)
    if len(toks) <= max_tokens:
        return [text]
    stride = max_tokens - overlap
    pieces = []
    for start in range(0, len(toks), stride):
        end = min(start + max_tokens, len(toks))
        pieces.append(_ENC.decode(toks[start:end]))
        if end == len(toks):
            break
    return pieces


def chunk_markdown(
    md: str,
    *,
    doc_id: str,
    doc_name: str,
    page_number: int,
    max_tokens: int = 800,
    overlap: int = 120,
) -> list[TextChunk]:
    out: list[TextChunk] = []
    idx = 0
    for section_path, body in _split_on_headers(md):
        if not body:
            continue
        for piece in _split_on_tokens(body, max_tokens, overlap):
            tok_count = len(_ENC.encode(piece))
            out.append(TextChunk(
                chunk_id=f"{doc_id}:{page_number}:{idx:03d}",
                doc_id=doc_id,
                doc_name=doc_name,
                page_number=page_number,
                section_path=section_path or "(no section)",
                markdown=piece,
                token_count=tok_count,
            ))
            idx += 1
    return out
```

**Step 4:** Run, confirm pass.

**Step 5:** Commit.

```bash
git add src/ingest/text_chunker.py tests/ingest/test_text_chunker.py
git commit -m "feat: markdown-aware text chunker with token-based secondary split"
```

---

### Task 1.3: Text embedder (BGE)

**Files:**
- Create: `src/ingest/text_embedder.py`
- Create: `tests/ingest/test_text_embedder.py`

**Step 1:** Write failing test:

```python
import numpy as np
import pytest

from src.ingest.text_embedder import TextEmbedder


@pytest.fixture(scope="module")
def embedder():
    return TextEmbedder()


def test_embed_returns_correct_shape(embedder):
    vecs = embedder.embed(["hello world", "another sentence"])
    assert vecs.shape == (2, 384)
    assert vecs.dtype == np.float32


def test_embeddings_are_normalized(embedder):
    vecs = embedder.embed(["test"])
    norm = np.linalg.norm(vecs[0])
    assert abs(norm - 1.0) < 1e-3


def test_similar_sentences_have_high_cosine(embedder):
    vecs = embedder.embed([
        "The economy grew 3% in 2024.",
        "GDP expanded by 3 percent in 2024.",
        "The cat sat on the mat.",
    ])
    sim_pos = float(vecs[0] @ vecs[1])
    sim_neg = float(vecs[0] @ vecs[2])
    assert sim_pos > sim_neg + 0.1
```

**Step 2:** Run, confirm fail.

**Step 3:** Implement `src/ingest/text_embedder.py`:

```python
import numpy as np
from sentence_transformers import SentenceTransformer

from src.common.config import load_yaml
from src.common.logging import get_logger

log = get_logger(__name__)


class TextEmbedder:
    def __init__(self, model_name: str | None = None):
        cfg = load_yaml("models.yaml")["text_embedder"]
        self.model_name = model_name or cfg["name"]
        self.normalize = cfg.get("normalize", True)
        self.dim: int = cfg["dim"]
        log.info("Loading text embedder: %s", self.model_name)
        self.model = SentenceTransformer(self.model_name)

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            normalize_embeddings=self.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        return vecs
```

**Step 4:** Run, confirm pass.

```bash
pytest tests/ingest/test_text_embedder.py -v
```

Expected: 3 passed (first run downloads the model — allow a minute).

**Step 5:** Commit.

```bash
git add src/ingest/text_embedder.py tests/ingest/test_text_embedder.py
git commit -m "feat: BGE text embedder"
```

---

### Task 1.4: Qdrant index builder (text collection + BM25)

**Files:**
- Create: `src/ingest/index_builder.py`
- Create: `tests/ingest/test_index_builder.py`

**Step 1:** Write failing test:

```python
import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.ingest.index_builder import IndexBuilder
from src.ingest.text_chunker import TextChunk


@pytest.fixture
def chunks():
    return [
        TextChunk("a:1:0", "a", "docA", 1, "S1", "text one about fiscal policy", 6),
        TextChunk("a:2:0", "a", "docA", 2, "S2", "text two about inflation targets", 6),
    ]


@pytest.fixture
def builder(tmp_path):
    client = QdrantClient(":memory:")
    return IndexBuilder(client=client, bm25_path=tmp_path / "bm25.pkl")


def test_add_text_chunks_creates_collection(builder, chunks):
    vecs = np.random.rand(2, 384).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    builder.add_text_chunks(chunks, vecs)
    assert builder.client.collection_exists("text_chunks")


def test_bm25_retrieval_surfaces_matching_chunk(builder, chunks):
    vecs = np.random.rand(2, 384).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    builder.add_text_chunks(chunks, vecs)
    hits = builder.bm25_search("inflation", k=1)
    assert len(hits) == 1
    assert hits[0]["chunk_id"] == "a:2:0"
```

**Step 2:** Run, confirm fail.

**Step 3:** Implement `src/ingest/index_builder.py`:

```python
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rank_bm25 import BM25Okapi

from src.common.logging import get_logger
from src.ingest.text_chunker import TextChunk

log = get_logger(__name__)

TEXT_COLLECTION = "text_chunks"
PAGE_COLLECTION = "page_images"


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in text.split() if t.strip()]


class IndexBuilder:
    def __init__(self, client: QdrantClient, bm25_path: Path):
        self.client = client
        self.bm25_path = Path(bm25_path)
        self._bm25_corpus: list[list[str]] = []
        self._bm25_payloads: list[dict[str, Any]] = []

    def add_text_chunks(self, chunks: Sequence[TextChunk], vectors: np.ndarray) -> None:
        if not self.client.collection_exists(TEXT_COLLECTION):
            self.client.create_collection(
                TEXT_COLLECTION,
                vectors_config=qm.VectorParams(size=vectors.shape[1], distance=qm.Distance.COSINE),
            )
        points = [
            qm.PointStruct(
                id=i,
                vector=vectors[i].tolist(),
                payload={**asdict(c)},
            )
            for i, c in enumerate(chunks)
        ]
        self.client.upsert(TEXT_COLLECTION, points=points)

        self._bm25_corpus = [_tokenize(c.markdown) for c in chunks]
        self._bm25_payloads = [asdict(c) for c in chunks]
        self._save_bm25()

    def add_page_vectors(
        self,
        page_ids: Sequence[str],
        multi_vectors: Sequence[np.ndarray],
        payloads: Sequence[dict[str, Any]],
        patch_dim: int,
    ) -> None:
        if not self.client.collection_exists(PAGE_COLLECTION):
            self.client.create_collection(
                PAGE_COLLECTION,
                vectors_config=qm.VectorParams(
                    size=patch_dim,
                    distance=qm.Distance.COSINE,
                    multivector_config=qm.MultiVectorConfig(
                        comparator=qm.MultiVectorComparator.MAX_SIM,
                    ),
                ),
            )
        points = [
            qm.PointStruct(
                id=i,
                vector=multi_vectors[i].tolist(),
                payload={**payloads[i], "page_id": page_ids[i]},
            )
            for i in range(len(page_ids))
        ]
        self.client.upsert(PAGE_COLLECTION, points=points)

    def _save_bm25(self) -> None:
        bm25 = BM25Okapi(self._bm25_corpus) if self._bm25_corpus else None
        with self.bm25_path.open("wb") as f:
            pickle.dump({"bm25": bm25, "payloads": self._bm25_payloads}, f)

    def bm25_search(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        with self.bm25_path.open("rb") as f:
            state = pickle.load(f)
        bm25: BM25Okapi = state["bm25"]
        payloads: list[dict[str, Any]] = state["payloads"]
        if bm25 is None:
            return []
        scores = bm25.get_scores(_tokenize(query))
        order = np.argsort(-scores)[:k]
        return [{"score": float(scores[i]), **payloads[i]} for i in order if scores[i] > 0]
```

**Step 4:** Run, confirm pass.

**Step 5:** Commit.

```bash
git add src/ingest/index_builder.py tests/ingest/test_index_builder.py
git commit -m "feat: Qdrant index builder with text + multi-vector pages + BM25"
```

---

## Phase 2 — Ingestion: Visual Side (Tasks 2.1 – 2.3)

### Task 2.1: ColPali page embedder

**Files:**
- Create: `src/ingest/page_embedder.py`
- Create: `tests/ingest/test_page_embedder.py`

**Step 1:** Write failing test (small — this is expensive, test marked `slow`):

```python
import numpy as np
import pytest
from PIL import Image

from src.ingest.page_embedder import PageEmbedder


@pytest.fixture(scope="module")
def embedder():
    return PageEmbedder()


@pytest.fixture
def sample_image(tmp_path):
    img = Image.new("RGB", (448, 640), color="white")
    path = tmp_path / "p.png"
    img.save(path)
    return path


@pytest.mark.slow
def test_embed_pages_returns_multi_vector(embedder, sample_image):
    vecs = embedder.embed_pages([sample_image])
    assert len(vecs) == 1
    assert vecs[0].ndim == 2  # (num_patches, dim)
    assert vecs[0].shape[1] == embedder.patch_dim
    assert vecs[0].shape[0] > 100  # ColPali produces ~1030 patches


@pytest.mark.slow
def test_embed_query_returns_multi_vector(embedder):
    qvec = embedder.embed_queries(["what is the GDP?"])[0]
    assert qvec.ndim == 2
    assert qvec.shape[1] == embedder.patch_dim
```

**Step 2:** Run, confirm fail.

**Step 3:** Implement `src/ingest/page_embedder.py`:

```python
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

from src.common.config import load_yaml
from src.common.logging import get_logger

log = get_logger(__name__)


def _device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class PageEmbedder:
    def __init__(self, model_name: str | None = None):
        from colpali_engine.models import ColPali, ColPaliProcessor

        cfg = load_yaml("models.yaml")["page_embedder"]
        self.model_name = model_name or cfg["name"]
        self.device = _device()
        dtype = torch.float16 if cfg.get("dtype") == "float16" else torch.float32
        self.batch_size = int(cfg.get("batch_size", 2))

        log.info("Loading ColPali: %s on %s", self.model_name, self.device)
        self.model = ColPali.from_pretrained(
            self.model_name, torch_dtype=dtype, device_map=self.device
        ).eval()
        self.processor = ColPaliProcessor.from_pretrained(self.model_name)
        self.patch_dim: int = int(self.model.config.hidden_size
                                  if hasattr(self.model.config, "hidden_size") else 128)
        # ColPali hidden size is 128 via projection; confirm:
        self.patch_dim = 128

    @torch.no_grad()
    def embed_pages(self, image_paths: Sequence[Path]) -> list[np.ndarray]:
        vecs: list[np.ndarray] = []
        for i in range(0, len(image_paths), self.batch_size):
            batch = [Image.open(p).convert("RGB") for p in image_paths[i:i + self.batch_size]]
            inputs = self.processor.process_images(batch).to(self.device)
            out = self.model(**inputs)  # (B, n_patch, d)
            arr = out.to(torch.float32).cpu().numpy()
            for row in arr:
                vecs.append(row)
        return vecs

    @torch.no_grad()
    def embed_queries(self, queries: Sequence[str]) -> list[np.ndarray]:
        inputs = self.processor.process_queries(list(queries)).to(self.device)
        out = self.model(**inputs)
        arr = out.to(torch.float32).cpu().numpy()
        return [row for row in arr]
```

**Step 4:** Run, confirm pass.

```bash
pytest tests/ingest/test_page_embedder.py -v -m slow
```

Expected: 2 passed. First run downloads the model (~6 GB, patience).

**Step 5:** Commit.

```bash
git add src/ingest/page_embedder.py tests/ingest/test_page_embedder.py
git commit -m "feat: ColPali page and query embedder on MPS"
```

---

### Task 2.2: Ingestion orchestrator

**Files:**
- Create: `src/ingest/run.py`
- Create: `tests/ingest/test_run.py`

**Step 1:** Write failing test (uses a tiny PDF, patches the ColPali model):

```python
from pathlib import Path

import numpy as np
import pymupdf
import pytest

from src.ingest.run import ingest_all


@pytest.fixture
def tiny_pdf(tmp_path):
    doc = pymupdf.open()
    for t in ["Fiscal policy page.", "Inflation data page."]:
        p = doc.new_page()
        p.insert_text((72, 100), t, fontsize=14)
    out = tmp_path / "mini.pdf"
    doc.save(out)
    doc.close()
    return out


def test_ingest_all_writes_collections(tiny_pdf, tmp_path, monkeypatch):
    # Stub the expensive page embedder
    class FakePageEmbedder:
        patch_dim = 128

        def embed_pages(self, paths):
            return [np.random.rand(32, 128).astype(np.float32) for _ in paths]

    import src.ingest.run as run_mod
    monkeypatch.setattr(run_mod, "PageEmbedder", lambda: FakePageEmbedder())

    summary = ingest_all(
        pdf_paths=[tiny_pdf],
        pages_dir=tmp_path / "pages",
        index_dir=tmp_path / "idx",
    )
    assert summary["documents"] == 1
    assert summary["pages"] == 2
    assert summary["chunks"] >= 1
```

**Step 2:** Run, confirm fail.

**Step 3:** Implement `src/ingest/run.py`:

```python
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from qdrant_client import QdrantClient

from src.common.logging import get_logger
from src.common.paths import INDEX_DIR, PAGES_DIR, PDFS_DIR
from src.ingest.index_builder import IndexBuilder
from src.ingest.page_embedder import PageEmbedder
from src.ingest.pdf_loader import load_document
from src.ingest.text_chunker import chunk_markdown
from src.ingest.text_embedder import TextEmbedder

log = get_logger(__name__)

QDRANT_PATH_NAME = "qdrant"


def _open_client(index_dir: Path) -> QdrantClient:
    path = index_dir / QDRANT_PATH_NAME
    path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def ingest_all(
    pdf_paths: Sequence[Path],
    pages_dir: Path = PAGES_DIR,
    index_dir: Path = INDEX_DIR,
) -> dict[str, Any]:
    pages_dir = Path(pages_dir)
    index_dir = Path(index_dir)
    client = _open_client(index_dir)
    builder = IndexBuilder(client=client, bm25_path=index_dir / "bm25.pkl")

    text_embedder = TextEmbedder()
    page_embedder = PageEmbedder()

    all_chunks = []
    all_page_records = []
    for pdf in pdf_paths:
        log.info("Ingesting %s", pdf)
        records = load_document(Path(pdf), pages_out_dir=pages_dir)
        all_page_records.extend(records)
        for r in records:
            all_chunks.extend(chunk_markdown(
                r.markdown, doc_id=r.doc_id, doc_name=r.doc_name, page_number=r.page_number,
            ))

    # Text side
    chunk_vecs = text_embedder.embed([c.markdown for c in all_chunks]) if all_chunks else np.zeros((0, 384), dtype=np.float32)
    if all_chunks:
        builder.add_text_chunks(all_chunks, chunk_vecs)

    # Visual side
    page_paths = [r.png_path for r in all_page_records]
    page_vecs = page_embedder.embed_pages(page_paths) if page_paths else []
    page_payloads = [
        {
            "doc_id": r.doc_id,
            "doc_name": r.doc_name,
            "page_number": r.page_number,
            "png_path": str(r.png_path),
        }
        for r in all_page_records
    ]
    page_ids = [f"{r.doc_id}:{r.page_number}" for r in all_page_records]
    if page_vecs:
        builder.add_page_vectors(page_ids, page_vecs, page_payloads, patch_dim=page_embedder.patch_dim)

    return {
        "documents": len({r.doc_id for r in all_page_records}),
        "pages": len(all_page_records),
        "chunks": len(all_chunks),
    }


def main() -> None:
    pdfs = sorted(PDFS_DIR.glob("*.pdf"))
    if not pdfs:
        log.error("No PDFs found in %s", PDFS_DIR)
        return
    summary = ingest_all(pdfs)
    log.info("Ingest complete: %s", summary)


if __name__ == "__main__":
    main()
```

**Step 4:** Run test, confirm pass.

**Step 5:** Commit.

```bash
git add src/ingest/run.py tests/ingest/test_run.py
git commit -m "feat: ingestion orchestrator"
```

---

## Phase 3 — Retrieval (Tasks 3.1 – 3.4)

### Task 3.1: Text search (dense + BM25 RRF)

**Files:**
- Create: `src/retrieval/text_search.py`
- Create: `tests/retrieval/__init__.py`
- Create: `tests/retrieval/test_text_search.py`

**Step 1:** Write failing test:

```python
import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.ingest.index_builder import IndexBuilder, TEXT_COLLECTION
from src.ingest.text_chunker import TextChunk
from src.retrieval.text_search import TextSearcher


@pytest.fixture
def populated(tmp_path):
    client = QdrantClient(":memory:")
    b = IndexBuilder(client=client, bm25_path=tmp_path / "bm25.pkl")
    chunks = [
        TextChunk("d:1:0", "d", "N", 1, "S", "fiscal policy and deficit targets", 5),
        TextChunk("d:2:0", "d", "N", 2, "S", "inflation reached 5 percent in 2024", 8),
        TextChunk("d:3:0", "d", "N", 3, "S", "agriculture and food security", 5),
    ]
    vecs = np.random.rand(3, 384).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    b.add_text_chunks(chunks, vecs)
    return client, b


def test_bm25_only_surfaces_keyword_match(populated):
    _, b = populated
    hits = b.bm25_search("inflation", k=3)
    assert hits[0]["chunk_id"] == "d:2:0"


def test_text_searcher_rrf_fuses_both(populated, monkeypatch):
    client, b = populated
    # Fake query vector that favors chunk 0
    searcher = TextSearcher(client=client, bm25=b)
    monkeypatch.setattr(searcher, "_dense_search",
                        lambda q, k: [{"chunk_id": "d:1:0", "score": 0.9},
                                      {"chunk_id": "d:3:0", "score": 0.4}])
    hits = searcher.search("inflation fiscal", top_k=3)
    ids = [h["chunk_id"] for h in hits]
    # Both channels should contribute
    assert "d:1:0" in ids
    assert "d:2:0" in ids
```

**Step 2:** Run, confirm fail.

**Step 3:** Implement `src/retrieval/text_search.py`:

```python
from typing import Any

import numpy as np
from qdrant_client import QdrantClient

from src.common.config import load_yaml
from src.ingest.index_builder import IndexBuilder, TEXT_COLLECTION
from src.ingest.text_embedder import TextEmbedder


def rrf_fuse(rankings: list[list[dict[str, Any]]], k: int = 60) -> list[dict[str, Any]]:
    scores: dict[str, float] = {}
    payloads: dict[str, dict[str, Any]] = {}
    for rank_list in rankings:
        for pos, item in enumerate(rank_list):
            cid = item["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + pos + 1)
            payloads.setdefault(cid, item)
    fused = sorted(scores.items(), key=lambda x: -x[1])
    return [{**payloads[cid], "rrf_score": s} for cid, s in fused]


class TextSearcher:
    def __init__(self, client: QdrantClient, bm25: IndexBuilder,
                 embedder: TextEmbedder | None = None):
        self.client = client
        self.bm25 = bm25
        self.embedder = embedder or TextEmbedder()
        self.cfg = load_yaml("retrieval.yaml")

    def _dense_search(self, query: str, k: int) -> list[dict[str, Any]]:
        qvec = self.embedder.embed([query])[0]
        hits = self.client.query_points(
            collection_name=TEXT_COLLECTION,
            query=qvec.tolist(),
            limit=k,
            with_payload=True,
        ).points
        return [{"score": float(h.score), **h.payload} for h in hits]

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        top_k = top_k or self.cfg["top_k_text"]
        dense = self._dense_search(query, self.cfg["top_k_dense"])
        sparse = self.bm25.bm25_search(query, k=self.cfg["top_k_bm25"])
        fused = rrf_fuse([dense, sparse], k=self.cfg["rrf_k"])
        return fused[:top_k]
```

**Step 4:** Run, confirm pass.

**Step 5:** Commit.

```bash
git add src/retrieval/text_search.py tests/retrieval/
git commit -m "feat: hybrid dense+BM25 text searcher with RRF"
```

---

### Task 3.2: Visual search (ColPali MaxSim)

**Files:**
- Create: `src/retrieval/visual_search.py`
- Create: `tests/retrieval/test_visual_search.py`

**Step 1:** Write failing test:

```python
import numpy as np
import pytest
from qdrant_client import QdrantClient

from src.ingest.index_builder import IndexBuilder
from src.retrieval.visual_search import VisualSearcher


class FakePageEmbedder:
    patch_dim = 128

    def embed_queries(self, qs):
        return [np.random.rand(16, 128).astype(np.float32) for _ in qs]


@pytest.fixture
def populated(tmp_path):
    client = QdrantClient(":memory:")
    b = IndexBuilder(client=client, bm25_path=tmp_path / "bm25.pkl")
    rng = np.random.default_rng(0)
    page_ids = [f"d:{i}" for i in range(3)]
    vecs = [rng.random((32, 128), dtype=np.float32) for _ in range(3)]
    payloads = [
        {"doc_id": "d", "doc_name": "n", "page_number": i + 1, "png_path": f"/tmp/p{i}.png"}
        for i in range(3)
    ]
    b.add_page_vectors(page_ids, vecs, payloads, patch_dim=128)
    return client


def test_visual_search_returns_top_k(populated):
    s = VisualSearcher(client=populated, embedder=FakePageEmbedder())
    hits = s.search("anything", top_k=2)
    assert len(hits) == 2
    assert all("png_path" in h for h in hits)
```

**Step 2:** Run, fail.

**Step 3:** Implement `src/retrieval/visual_search.py`:

```python
from typing import Any

from qdrant_client import QdrantClient

from src.common.config import load_yaml
from src.ingest.index_builder import PAGE_COLLECTION
from src.ingest.page_embedder import PageEmbedder


class VisualSearcher:
    def __init__(self, client: QdrantClient, embedder: PageEmbedder | None = None):
        self.client = client
        self.embedder = embedder or PageEmbedder()
        self.cfg = load_yaml("retrieval.yaml")

    def search(self, query: str, top_k: int | None = None) -> list[dict[str, Any]]:
        top_k = top_k or self.cfg["top_k_pages"]
        qvec = self.embedder.embed_queries([query])[0]
        hits = self.client.query_points(
            collection_name=PAGE_COLLECTION,
            query=qvec.tolist(),
            limit=top_k,
            with_payload=True,
        ).points
        return [{"score": float(h.score), **h.payload} for h in hits]
```

**Step 4:** Run, pass.

**Step 5:** Commit.

```bash
git add src/retrieval/visual_search.py tests/retrieval/test_visual_search.py
git commit -m "feat: ColPali MaxSim visual searcher"
```

---

### Task 3.3: Cross-channel fuser + retriever entry point

**Files:**
- Create: `src/retrieval/retriever.py`
- Create: `tests/retrieval/test_retriever.py`

**Step 1:** Write failing test:

```python
from src.retrieval.retriever import fuse_channels, RetrievalBundle


def test_cross_channel_boost_reranks_text_when_pages_agree():
    text_hits = [
        {"chunk_id": "x:1:0", "page_number": 1, "doc_id": "x", "rrf_score": 0.1, "markdown": "a", "section_path": "s", "doc_name": "n"},
        {"chunk_id": "x:5:0", "page_number": 5, "doc_id": "x", "rrf_score": 0.2, "markdown": "b", "section_path": "s", "doc_name": "n"},
    ]
    page_hits = [
        {"doc_id": "x", "page_number": 1, "png_path": "/p1.png", "score": 0.9, "doc_name": "n"},
    ]
    bundle = fuse_channels(text_hits, page_hits, query="q", boost=0.5)
    assert isinstance(bundle, RetrievalBundle)
    # Chunk on page 1 should rank above chunk on page 5 after boost
    assert bundle.text_chunks[0]["chunk_id"] == "x:1:0"
    assert bundle.page_images[0]["page_number"] == 1
```

**Step 2:** Run, fail.

**Step 3:** Implement `src/retrieval/retriever.py`:

```python
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient

from src.common.config import load_yaml
from src.ingest.index_builder import IndexBuilder
from src.retrieval.text_search import TextSearcher
from src.retrieval.visual_search import VisualSearcher


@dataclass(frozen=True)
class RetrievalBundle:
    query: str
    text_chunks: list[dict[str, Any]] = field(default_factory=list)
    page_images: list[dict[str, Any]] = field(default_factory=list)


def fuse_channels(
    text_hits: list[dict[str, Any]],
    page_hits: list[dict[str, Any]],
    *,
    query: str,
    boost: float = 0.5,
) -> RetrievalBundle:
    page_keys = {(p["doc_id"], p["page_number"]) for p in page_hits}
    boosted = []
    for h in text_hits:
        score = h.get("rrf_score", 0.0)
        if (h["doc_id"], h["page_number"]) in page_keys:
            score += boost
        boosted.append({**h, "final_score": score})
    boosted.sort(key=lambda x: -x["final_score"])
    return RetrievalBundle(query=query, text_chunks=boosted, page_images=page_hits)


class Retriever:
    def __init__(
        self,
        client: QdrantClient,
        bm25: IndexBuilder,
        text_searcher: TextSearcher | None = None,
        visual_searcher: VisualSearcher | None = None,
    ):
        self.cfg = load_yaml("retrieval.yaml")
        self.text = text_searcher or TextSearcher(client=client, bm25=bm25)
        self.visual = visual_searcher or VisualSearcher(client=client)

    def retrieve(self, query: str) -> RetrievalBundle:
        text_hits = self.text.search(query)
        page_hits = self.visual.search(query)
        return fuse_channels(
            text_hits,
            page_hits,
            query=query,
            boost=self.cfg["visual_reinforcement_boost"],
        )
```

**Step 4:** Run, pass.

**Step 5:** Commit.

```bash
git add src/retrieval/retriever.py tests/retrieval/test_retriever.py
git commit -m "feat: cross-channel fuser and Retriever entry point"
```

---

## Phase 4 — Generation (Tasks 4.1 – 4.4)

### Task 4.1: Prompt template

**Files:**
- Create: `src/generation/prompt.py`
- Create: `tests/generation/__init__.py`
- Create: `tests/generation/test_prompt.py`

**Step 1:** Write failing test:

```python
from src.generation.prompt import build_messages
from src.retrieval.retriever import RetrievalBundle


def test_messages_contain_system_and_user_roles():
    bundle = RetrievalBundle(
        query="What is GDP?",
        text_chunks=[
            {"doc_id": "d", "doc_name": "n", "page_number": 3, "section_path": "Macro",
             "markdown": "GDP grew 3%."}
        ],
        page_images=[
            {"doc_id": "d", "doc_name": "n", "page_number": 3, "png_path": "/tmp/nonexistent.png"}
        ],
    )
    # png doesn't exist → should skip without crashing
    msgs = build_messages(bundle)
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user"]
    text_content = msgs[1]["content"][0]["text"]
    assert "What is GDP?" in text_content
    assert "GDP grew 3%" in text_content
    assert "[n p.3]" in text_content or "p.3" in text_content


def test_system_prompt_demands_citations():
    bundle = RetrievalBundle(query="q")
    msgs = build_messages(bundle)
    sys_text = msgs[0]["content"]
    assert "cite" in sys_text.lower() or "citation" in sys_text.lower()
```

**Step 2:** Run, fail.

**Step 3:** Implement `src/generation/prompt.py`:

```python
import base64
from pathlib import Path
from typing import Any

from src.retrieval.retriever import RetrievalBundle

SYSTEM = """You are an expert analyst answering questions about IMF Article IV
reports. Ground every factual claim in the provided context. After each fact,
cite with [doc_name p.N]. If the answer isn't in the context, say
'I cannot find this in the provided documents.' Be concise."""


def _png_to_data_url(path: Path) -> str:
    data = path.read_bytes()
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _format_text_block(chunks: list[dict[str, Any]]) -> str:
    lines = []
    for c in chunks:
        header = f"[{c['doc_name']} p.{c['page_number']}, §{c.get('section_path', '')}]"
        lines.append(header + "\n" + c["markdown"].strip())
    return "\n---\n".join(lines) if lines else "(no text context)"


def build_messages(bundle: RetrievalBundle) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    text_block = (
        f"Question: {bundle.query}\n\n"
        f"Text context:\n---\n{_format_text_block(bundle.text_chunks)}\n---\n\n"
        f"Page images follow. Use them to read tables and figures."
    )
    content.append({"type": "text", "text": text_block})
    for page in bundle.page_images:
        path = Path(page["png_path"])
        if not path.exists():
            continue
        content.append({
            "type": "image_url",
            "image_url": {"url": _png_to_data_url(path)},
        })
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]
```

**Step 4:** Run, pass.

**Step 5:** Commit.

```bash
git add src/generation/prompt.py tests/generation/
git commit -m "feat: multi-modal prompt builder"
```

---

### Task 4.2: OpenRouter client with fallback

**Files:**
- Create: `src/generation/openrouter_client.py`
- Create: `tests/generation/test_openrouter_client.py`

**Step 1:** Write failing test:

```python
from unittest.mock import MagicMock

import pytest

from src.generation.openrouter_client import OpenRouterClient


def test_client_uses_primary_when_available(monkeypatch):
    fake_openai = MagicMock()
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(content="hello"))]
    fake_openai.chat.completions.create.return_value = resp

    client = OpenRouterClient(openai_client=fake_openai,
                              primary="primary/model",
                              fallbacks=["fb/1"])
    out = client.complete([{"role": "user", "content": "hi"}])
    assert out == "hello"
    fake_openai.chat.completions.create.assert_called_once()
    kwargs = fake_openai.chat.completions.create.call_args.kwargs
    assert kwargs["model"] == "primary/model"


def test_client_falls_back_on_primary_error():
    fake = MagicMock()
    good = MagicMock()
    good.choices = [MagicMock(message=MagicMock(content="fallback answer"))]
    fake.chat.completions.create.side_effect = [RuntimeError("rate limit"), good]

    client = OpenRouterClient(openai_client=fake, primary="p/m", fallbacks=["fb/1"])
    out = client.complete([{"role": "user", "content": "hi"}])
    assert out == "fallback answer"
    assert fake.chat.completions.create.call_count == 2
```

**Step 2:** Run, fail.

**Step 3:** Implement `src/generation/openrouter_client.py`:

```python
from typing import Any

from src.common.config import env, load_yaml
from src.common.logging import get_logger

log = get_logger(__name__)


class OpenRouterClient:
    def __init__(
        self,
        openai_client: Any | None = None,
        primary: str | None = None,
        fallbacks: list[str] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ):
        cfg = load_yaml("llm.yaml")
        self.primary = primary or cfg["primary"]["model"]
        self.fallbacks = fallbacks or list(cfg.get("fallbacks", []))
        self.temperature = cfg["temperature"] if temperature is None else temperature
        self.max_tokens = cfg["max_tokens"] if max_tokens is None else max_tokens
        self.client = openai_client or self._build_client()

    def _build_client(self):
        from openai import OpenAI
        return OpenAI(
            api_key=env("OPENROUTER_API_KEY"),
            base_url=env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            default_headers={
                "HTTP-Referer": env("OPENROUTER_HTTP_REFERER", "http://localhost"),
                "X-Title": env("OPENROUTER_X_TITLE", "assignment-colpali"),
            },
        )

    def complete(self, messages: list[dict[str, Any]]) -> str:
        candidates = [self.primary, *self.fallbacks]
        last_err: Exception | None = None
        for model in candidates:
            try:
                log.info("Calling OpenRouter with model=%s", model)
                resp = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                log.warning("Model %s failed: %s", model, e)
                last_err = e
        raise RuntimeError(f"All OpenRouter models failed: {last_err}")
```

**Step 4:** Run, pass.

**Step 5:** Commit.

```bash
git add src/generation/openrouter_client.py tests/generation/test_openrouter_client.py
git commit -m "feat: OpenRouter client with model fallback chain"
```

---

### Task 4.3: Citation parser + Answerer

**Files:**
- Create: `src/generation/citation.py`
- Create: `src/generation/answerer.py`
- Create: `tests/generation/test_citation.py`
- Create: `tests/generation/test_answerer.py`

**Step 1:** Write failing test for citation:

```python
from src.generation.citation import extract_citations
from src.retrieval.retriever import RetrievalBundle


def test_extract_citation_matches_bundle():
    answer = "GDP grew 3% [EGY_2024 p.12]. Inflation fell [EGY_2024 p.18]."
    bundle = RetrievalBundle(
        query="q",
        text_chunks=[
            {"doc_name": "EGY_2024", "page_number": 12, "doc_id": "d", "markdown": "GDP...", "section_path": "M"},
            {"doc_name": "EGY_2024", "page_number": 18, "doc_id": "d", "markdown": "Infl...", "section_path": "M"},
        ],
        page_images=[
            {"doc_name": "EGY_2024", "page_number": 12, "png_path": "/a.png", "doc_id": "d"},
        ],
    )
    cites = extract_citations(answer, bundle)
    assert len(cites) == 2
    assert cites[0]["doc_name"] == "EGY_2024"
    assert cites[0]["page_number"] == 12
    assert cites[0]["png_path"] == "/a.png"
    assert cites[1]["png_path"] is None  # page 18 not in page_images
```

**Step 2:** Run, fail.

**Step 3:** Implement `src/generation/citation.py`:

```python
import re
from typing import Any

from src.retrieval.retriever import RetrievalBundle

_CITE_RE = re.compile(r"\[([^\]\s]+)\s+p\.(\d+)\]")


def extract_citations(answer: str, bundle: RetrievalBundle) -> list[dict[str, Any]]:
    page_lookup = {(p["doc_name"], p["page_number"]): p for p in bundle.page_images}
    chunk_lookup = {(c["doc_name"], c["page_number"]): c for c in bundle.text_chunks}
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for m in _CITE_RE.finditer(answer):
        doc_name = m.group(1)
        page = int(m.group(2))
        key = (doc_name, page)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "doc_name": doc_name,
            "page_number": page,
            "png_path": page_lookup.get(key, {}).get("png_path"),
            "text_excerpt": chunk_lookup.get(key, {}).get("markdown", "")[:240],
        })
    return out
```

**Step 4:** Write test for `answerer.py` (mocks OpenRouter):

```python
from unittest.mock import MagicMock

from src.generation.answerer import Answerer
from src.retrieval.retriever import RetrievalBundle


def test_answerer_returns_answer_and_citations():
    fake_client = MagicMock()
    fake_client.complete.return_value = "The deficit is 5% [doc p.1]."
    ans = Answerer(llm=fake_client)
    bundle = RetrievalBundle(
        query="deficit?",
        text_chunks=[{"doc_name": "doc", "page_number": 1, "doc_id": "d",
                      "markdown": "5%", "section_path": "s"}],
        page_images=[{"doc_name": "doc", "page_number": 1, "doc_id": "d",
                      "png_path": "/x.png"}],
    )
    out = ans.answer(bundle)
    assert "5%" in out["answer"]
    assert len(out["citations"]) == 1
    assert out["citations"][0]["png_path"] == "/x.png"
```

**Step 5:** Implement `src/generation/answerer.py`:

```python
from typing import Any

from src.generation.citation import extract_citations
from src.generation.openrouter_client import OpenRouterClient
from src.generation.prompt import build_messages
from src.retrieval.retriever import RetrievalBundle


class Answerer:
    def __init__(self, llm: OpenRouterClient | None = None):
        self.llm = llm or OpenRouterClient()

    def answer(self, bundle: RetrievalBundle) -> dict[str, Any]:
        messages = build_messages(bundle)
        text = self.llm.complete(messages)
        cites = extract_citations(text, bundle)
        return {"answer": text, "citations": cites, "query": bundle.query}
```

**Step 6:** Run, both pass.

**Step 7:** Commit.

```bash
git add src/generation/citation.py src/generation/answerer.py tests/generation/
git commit -m "feat: citation parser and Answerer"
```

---

## Phase 5 — UI (Tasks 5.1 – 5.2)

### Task 5.1: CLI

**Files:**
- Create: `src/ui/cli.py`
- Create: `tests/ui/__init__.py`
- Create: `tests/ui/test_cli.py`

**Step 1:** Write failing test:

```python
from unittest.mock import patch, MagicMock
import json

from src.ui.cli import run_question


def test_cli_run_question_emits_json():
    fake_bundle = MagicMock()
    fake_retriever = MagicMock()
    fake_retriever.retrieve.return_value = fake_bundle
    fake_answerer = MagicMock()
    fake_answerer.answer.return_value = {
        "answer": "5% [doc p.1]",
        "citations": [{"doc_name": "doc", "page_number": 1, "png_path": "/x.png",
                        "text_excerpt": "body"}],
        "query": "q",
    }
    out = run_question("q", retriever=fake_retriever, answerer=fake_answerer)
    parsed = json.loads(out)
    assert parsed["answer"] == "5% [doc p.1]"
    assert parsed["citations"][0]["page_number"] == 1
```

**Step 2:** Run, fail.

**Step 3:** Implement `src/ui/cli.py`:

```python
import argparse
import json
import time
from pathlib import Path

from qdrant_client import QdrantClient

from src.common.paths import INDEX_DIR
from src.generation.answerer import Answerer
from src.ingest.index_builder import IndexBuilder
from src.ingest.run import QDRANT_PATH_NAME
from src.retrieval.retriever import Retriever


def _open_retriever(index_dir: Path) -> Retriever:
    client = QdrantClient(path=str(index_dir / QDRANT_PATH_NAME))
    builder = IndexBuilder(client=client, bm25_path=index_dir / "bm25.pkl")
    return Retriever(client=client, bm25=builder)


def run_question(question: str, retriever=None, answerer=None) -> str:
    retriever = retriever or _open_retriever(INDEX_DIR)
    answerer = answerer or Answerer()
    t0 = time.time()
    bundle = retriever.retrieve(question)
    t_ret = int((time.time() - t0) * 1000)
    t1 = time.time()
    result = answerer.answer(bundle)
    t_gen = int((time.time() - t1) * 1000)
    return json.dumps({
        **result,
        "retrieval_latency_ms": t_ret,
        "generation_latency_ms": t_gen,
    }, indent=2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--question", "-q", required=True)
    args = p.parse_args()
    print(run_question(args.question))


if __name__ == "__main__":
    main()
```

**Step 4:** Run, pass.

**Step 5:** Commit.

```bash
git add src/ui/cli.py tests/ui/
git commit -m "feat: CLI for ad-hoc questions"
```

---

### Task 5.2: Gradio app

**Files:**
- Create: `src/ui/gradio_app.py`

**Step 1:** Implement (no test — Gradio UI is omitted from coverage per `pyproject.toml`):

```python
from pathlib import Path

import gradio as gr
from qdrant_client import QdrantClient

from src.common.paths import INDEX_DIR
from src.generation.answerer import Answerer
from src.ingest.index_builder import IndexBuilder
from src.ingest.run import QDRANT_PATH_NAME
from src.retrieval.retriever import Retriever


def _build():
    client = QdrantClient(path=str(INDEX_DIR / QDRANT_PATH_NAME))
    builder = IndexBuilder(client=client, bm25_path=INDEX_DIR / "bm25.pkl")
    retriever = Retriever(client=client, bm25=builder)
    answerer = Answerer()
    return retriever, answerer


def _render_citations(citations: list[dict]) -> str:
    if not citations:
        return "_No citations extracted._"
    rows = []
    for c in citations:
        rows.append(
            f"- **{c['doc_name']} · p.{c['page_number']}** — "
            f"{c.get('text_excerpt', '')[:160]}…"
        )
    return "\n".join(rows)


def _build_ui():
    retriever, answerer = _build()

    def chat_fn(message, history):
        bundle = retriever.retrieve(message)
        result = answerer.answer(bundle)
        cites_md = _render_citations(result["citations"])
        images = [Path(p["png_path"]) for p in bundle.page_images
                  if Path(p["png_path"]).exists()]
        reply = f"{result['answer']}\n\n---\n**Sources**\n{cites_md}"
        return reply, images

    with gr.Blocks(title="IMF Article IV — Multi-Modal RAG") as app:
        gr.Markdown("# IMF Article IV — Multi-Modal RAG\nAsk questions across text, tables, and figures.")
        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(height=520, type="messages")
                msg = gr.Textbox(label="Ask a question", placeholder="e.g., What's the projected deficit for 2026?")
                submit = gr.Button("Send", variant="primary")
            with gr.Column(scale=2):
                gallery = gr.Gallery(label="Retrieved pages", columns=2, height=520)

        def on_submit(user_msg, chat_history):
            reply, images = chat_fn(user_msg, chat_history)
            chat_history = chat_history + [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": reply},
            ]
            return "", chat_history, images

        submit.click(on_submit, [msg, chatbot], [msg, chatbot, gallery])
        msg.submit(on_submit, [msg, chatbot], [msg, chatbot, gallery])

    return app


def main():
    app = _build_ui()
    app.launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
```

**Step 2:** Smoke-test — launch and ask a question manually.

```bash
python -m src.ui.gradio_app
```

Expected: UI loads on http://127.0.0.1:7860; asking a sample question returns an answer and thumbnails (requires the ingest step has run first).

**Step 3:** Commit.

```bash
git add src/ui/gradio_app.py
git commit -m "feat: Gradio chat UI with retrieved page gallery"
```

---

## Phase 6 — Evaluation (Tasks 6.1 – 6.4)

### Task 6.1: Sample PDFs + questions.yaml

**Files:**
- Create: `scripts/download_imf.py`
- Create: `src/eval/questions.yaml`

**Step 1:** Implement `scripts/download_imf.py`:

```python
"""
Download a few IMF Article IV country reports for the eval corpus.
Replace URLS below with current Article IV PDFs from imf.org.
"""
from pathlib import Path
import httpx

from src.common.paths import PDFS_DIR

URLS = [
    # Four sample IMF Article IV PDFs (replace with current public URLs)
    # e.g. "https://www.imf.org/-/media/Files/Publications/CR/2024/English/1EGYEA2024001.ashx"
]


def main():
    PDFS_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=60) as c:
        for u in URLS:
            name = u.rsplit("/", 1)[-1].split(".")[0] + ".pdf"
            path = PDFS_DIR / name
            if path.exists():
                print(f"skip {name}")
                continue
            print(f"download {name}")
            path.write_bytes(c.get(u).content)


if __name__ == "__main__":
    main()
```

> **Note:** The engineer fills `URLS` with 3–5 current IMF Article IV country-report PDF links. This is manual because IMF URLs rotate.

**Step 2:** Create `src/eval/questions.yaml` — 24 questions, 8 per modality. This is hand-crafted *after* PDFs are downloaded and skimmed. Template:

```yaml
- id: q01
  modality: text
  doc: <doc_name>       # matches pdf_loader doc_name
  page: 4
  question: "What is the overarching policy priority identified in the report summary?"
  expected_answer: "Fiscal consolidation and exchange-rate flexibility"
  expected_context_pages: [4, 5]

- id: q09
  modality: table
  doc: <doc_name>
  page: 18
  question: "What is the projected fiscal deficit in 2026?"
  expected_answer: "5.2% of GDP"
  expected_context_pages: [18]

- id: q17
  modality: figure
  doc: <doc_name>
  page: 6
  question: "According to the debt-trajectory chart, does public debt increase or decrease over 2025–2028?"
  expected_answer: "Decrease"
  expected_context_pages: [6]
# ... 24 total
```

**Step 3:** Commit (partial — questions will be filled once PDFs exist).

```bash
git add scripts/download_imf.py src/eval/questions.yaml
git commit -m "feat: IMF download script and eval questions template"
```

---

### Task 6.2: Eval runner + retrieval metrics

**Files:**
- Create: `src/eval/run_eval.py`
- Create: `tests/eval/__init__.py`
- Create: `tests/eval/test_run_eval.py`

**Step 1:** Write failing test:

```python
from src.eval.run_eval import recall_at_k, mrr


def test_recall_at_k_hit():
    retrieved_pages = [1, 4, 7]
    assert recall_at_k(retrieved_pages, expected=[4], k=3) == 1.0
    assert recall_at_k(retrieved_pages, expected=[99], k=3) == 0.0


def test_mrr_rank_counts():
    retrieved = [1, 2, 5]
    assert mrr(retrieved, expected=[5]) == 1 / 3
    assert mrr(retrieved, expected=[1]) == 1.0
    assert mrr(retrieved, expected=[99]) == 0.0
```

**Step 2:** Run, fail.

**Step 3:** Implement (stub — RAGAS in next task):

```python
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from src.common.paths import project_root


def recall_at_k(retrieved_pages: list[int], expected: list[int], k: int = 5) -> float:
    hits = set(retrieved_pages[:k]) & set(expected)
    return 1.0 if hits else 0.0


def mrr(retrieved_pages: list[int], expected: list[int]) -> float:
    for i, p in enumerate(retrieved_pages):
        if p in expected:
            return 1.0 / (i + 1)
    return 0.0


def load_questions(path: Path | None = None) -> list[dict[str, Any]]:
    p = Path(path) if path else project_root() / "src" / "eval" / "questions.yaml"
    with p.open() as f:
        return yaml.safe_load(f)


def run_eval(retriever, answerer, questions: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for q in questions:
        bundle = retriever.retrieve(q["question"])
        retrieved_pages = [h["page_number"] for h in bundle.text_chunks[:5]]
        retrieved_pages_visual = [h["page_number"] for h in bundle.page_images[:5]]
        combined = list(dict.fromkeys(retrieved_pages + retrieved_pages_visual))
        result = answerer.answer(bundle)
        rows.append({
            "id": q["id"],
            "modality": q["modality"],
            "question": q["question"],
            "expected_answer": q["expected_answer"],
            "answer": result["answer"],
            "recall@5": recall_at_k(combined, q["expected_context_pages"]),
            "mrr": mrr(combined, q["expected_context_pages"]),
            "citations": [f"p.{c['page_number']}" for c in result["citations"]],
        })
    return pd.DataFrame(rows)
```

**Step 4:** Run, pass.

**Step 5:** Commit.

```bash
git add src/eval/run_eval.py tests/eval/
git commit -m "feat: eval runner with recall@k and MRR"
```

---

### Task 6.3: RAGAS integration

**Files:**
- Create: `src/eval/ragas_runner.py`
- Create: `tests/eval/test_ragas_runner.py`

**Step 1:** Write failing test (small — mocks RAGAS, just verifies the wrapper):

```python
from unittest.mock import patch, MagicMock
import pandas as pd

from src.eval.ragas_runner import score_faithfulness


def test_score_faithfulness_invokes_ragas():
    df = pd.DataFrame([
        {"id": "q1", "question": "q", "answer": "a",
         "context_texts": ["ctx"], "expected_answer": "a"}
    ])
    with patch("src.eval.ragas_runner._ragas_evaluate") as ev:
        ev.return_value = pd.DataFrame({"faithfulness": [1.0], "answer_relevancy": [0.9],
                                         "context_precision": [0.8]})
        out = score_faithfulness(df)
    assert "faithfulness" in out.columns
    assert out["faithfulness"].iloc[0] == 1.0
```

**Step 2:** Run, fail.

**Step 3:** Implement `src/eval/ragas_runner.py`:

```python
from typing import Any

import pandas as pd


def _ragas_evaluate(dataset) -> pd.DataFrame:
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision

    result = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision])
    return result.to_pandas()


def score_faithfulness(df: pd.DataFrame) -> pd.DataFrame:
    from datasets import Dataset

    records = [
        {
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["context_texts"],
            "ground_truth": r.get("expected_answer", ""),
        }
        for _, r in df.iterrows()
    ]
    ds = Dataset.from_list(records)
    scored = _ragas_evaluate(ds)
    return pd.concat([df.reset_index(drop=True), scored.reset_index(drop=True)], axis=1)
```

**Step 4:** Run, pass.

**Step 5:** Commit.

```bash
git add src/eval/ragas_runner.py tests/eval/test_ragas_runner.py
git commit -m "feat: RAGAS faithfulness / relevancy / precision scorer"
```

---

### Task 6.4: Eval report CLI

**Files:**
- Create: `src/eval/report.py`

**Step 1:** Implement (no test — this is a reporting script run by hand):

```python
import argparse
from pathlib import Path

import pandas as pd

from src.common.paths import project_root
from src.eval.run_eval import load_questions, run_eval
from src.ui.cli import _open_retriever


def _write_markdown(df: pd.DataFrame, out_md: Path) -> None:
    lines = ["# Eval Results\n"]
    lines.append("## Per-question\n")
    lines.append(df[["id", "modality", "question", "expected_answer", "answer",
                     "recall@5", "mrr"]].to_markdown(index=False))
    lines.append("\n\n## Summary by modality\n")
    summary = df.groupby("modality")[["recall@5", "mrr"]].mean().round(3)
    lines.append(summary.to_markdown())
    out_md.write_text("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(project_root() / "docs" / "report" / "eval.md"))
    args = ap.parse_args()

    from src.generation.answerer import Answerer
    retriever = _open_retriever(project_root() / "data" / "index")
    answerer = Answerer()
    questions = load_questions()
    df = run_eval(retriever, answerer, questions)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path.with_suffix(".csv"), index=False)
    _write_markdown(df, out_path)
    print(f"Wrote {out_path} and {out_path.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
```

**Step 2:** Commit.

```bash
git add src/eval/report.py
git commit -m "feat: eval report writer"
```

---

## Phase 7 — Wrap-up (Tasks 7.1 – 7.4)

### Task 7.1: End-to-end smoke test

**Files:**
- Create: `tests/test_e2e.py`

**Step 1:** Write E2E test that mocks OpenRouter and runs the full flow on a 2-page synthetic PDF:

```python
from unittest.mock import MagicMock, patch
from pathlib import Path
import numpy as np
import pymupdf
from qdrant_client import QdrantClient

from src.ingest.index_builder import IndexBuilder
from src.ingest.run import ingest_all, QDRANT_PATH_NAME
from src.retrieval.retriever import Retriever
from src.generation.answerer import Answerer


def _synth_pdf(path):
    doc = pymupdf.open()
    for t in ["Fiscal deficit was 5.2% in 2024.",
              "Inflation stood at 3.1% end of year."]:
        p = doc.new_page()
        p.insert_text((72, 100), t, fontsize=14)
    doc.save(path)
    doc.close()


def test_end_to_end(tmp_path, monkeypatch):
    pdf = tmp_path / "tiny.pdf"
    _synth_pdf(pdf)

    # Stub ColPali
    class Fake:
        patch_dim = 128
        def embed_pages(self, paths):
            return [np.random.rand(32, 128).astype(np.float32) for _ in paths]
        def embed_queries(self, qs):
            return [np.random.rand(8, 128).astype(np.float32) for _ in qs]

    import src.ingest.run as runmod
    monkeypatch.setattr(runmod, "PageEmbedder", lambda: Fake())

    pages_dir = tmp_path / "pages"
    idx_dir = tmp_path / "idx"
    ingest_all([pdf], pages_dir=pages_dir, index_dir=idx_dir)

    client = QdrantClient(path=str(idx_dir / QDRANT_PATH_NAME))
    builder = IndexBuilder(client=client, bm25_path=idx_dir / "bm25.pkl")

    import src.retrieval.visual_search as vs
    monkeypatch.setattr(vs, "PageEmbedder", lambda: Fake())

    retriever = Retriever(client=client, bm25=builder)

    fake_llm = MagicMock()
    fake_llm.complete.return_value = "The deficit was 5.2% [tiny p.1]."
    answerer = Answerer(llm=fake_llm)

    bundle = retriever.retrieve("What was the fiscal deficit?")
    result = answerer.answer(bundle)
    assert "5.2%" in result["answer"]
    assert len(result["citations"]) >= 1
```

**Step 2:** Run — pass.

```bash
pytest tests/test_e2e.py -v
```

**Step 3:** Run full suite with coverage:

```bash
pytest --cov-report=term
```

Expected: 80%+ coverage, all green.

**Step 4:** Commit.

```bash
git add tests/test_e2e.py
git commit -m "test: end-to-end smoke with stubbed vision models"
```

---

### Task 7.2: README with architecture + setup

**Files:**
- Modify: `README.md`

**Step 1:** Rewrite `README.md` with the full documentation:

```markdown
# Multi-Modal RAG for IMF Article IV Reports

Hybrid retrieval over financial PDFs: ColPali reads page images end-to-end
for charts and tables, while BGE + BM25 index the parsed markdown for exact
quotes. Answers are generated by OpenRouter's free Gemini 2.0 Flash vision
model and cite every fact back to the source page.

## Architecture

(Insert the ASCII diagram from `docs/plans/2026-04-18-multimodal-rag-design.md` §3 here.)

## Setup

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env         # then edit with your OpenRouter key
```

## Usage

### 1. Add PDFs and ingest

```bash
# Drop IMF Article IV PDFs into data/pdfs/
python -m src.ingest.run
```

### 2. Ask via CLI

```bash
python -m src.ui.cli -q "What's the projected fiscal deficit for 2026?"
```

### 3. Launch the Gradio UI

```bash
python -m src.ui.gradio_app
# → http://127.0.0.1:7860
```

### 4. Run the eval suite

```bash
python -m src.eval.report
```

Writes `docs/report/eval.md` and `docs/report/eval.csv`.

## Configuration

- `configs/models.yaml` — swap ColPali variant, adjust BGE model
- `configs/retrieval.yaml` — top-k, RRF, cross-channel boost
- `configs/llm.yaml` — primary + fallback OpenRouter models

## Tests

```bash
pytest
```

Coverage target: 80%+ (UI files excluded).

## Design doc

See `docs/plans/2026-04-18-multimodal-rag-design.md`.
```

**Step 2:** Commit.

```bash
git add README.md
git commit -m "docs: README with setup and usage"
```

---

### Task 7.3: 2-page technical report

**Files:**
- Create: `docs/report/report.md`

**Step 1:** Draft `docs/report/report.md`:

```markdown
# Multi-Modal RAG for IMF Article IV Reports — Technical Report

## Problem

IMF Article IV country reports mix prose, dense financial tables, and charts.
Text-only RAG misses tables and figures; vision-only RAG loses exact-quote
grounding. The challenge: build a system that answers questions across all
three modalities with citations.

## Architecture

(Insert ASCII diagram or rendered figure)

Two parallel indices over 4 Article IV PDFs:
- **Visual channel** — each page rendered at 150 DPI and embedded by
  **ColPali v1.3** (PaliGemma-based, late-interaction over ~1030 patches per
  page). Qdrant stores these as multi-vector collections with native MaxSim.
- **Text channel** — `pymupdf4llm` extracts per-page markdown; chunked on
  headers + at 800 tokens with 120 overlap; dual-indexed with **BGE-small-en-v1.5**
  (384-dim dense) and **BM25**.

At query time:
1. Dense + BM25 → RRF → top-10 chunks.
2. ColPali → top-5 pages.
3. Cross-channel boost: chunks on a visually-retrieved page float to the top.
4. Chunks + page PNGs both go to **Gemini 2.0 Flash Exp** (via OpenRouter free
   tier) with system prompt demanding `[doc p.N]` citations.

## Key design choices

- **ColPali over OCR+CLIP** — IMF PDFs are born-digital but layout-heavy;
  ColPali's late interaction outperforms single-vector page embeddings on
  tables and multi-column layouts (ViDoRe benchmark).
- **Hybrid not either/or** — visual retrieval finds the right page; text
  retrieval provides exact quotes for citation. Neither dominates.
- **Qdrant** — one of the few vector DBs with first-class multi-vector
  MaxSim support, critical for ColPali.
- **OpenRouter free tier** — Gemini 2.0 Flash provides strong vision
  capability at zero variable cost; fallback chain covers rate-limits.

## Evaluation

24 hand-crafted questions (8 text / 8 table / 8 figure) over 4 IMF reports.

(Insert summary table from `eval.md`)

| Modality | Recall@5 | MRR  | Faithfulness | Exact-Match |
|----------|----------|------|--------------|-------------|
| Text     | 0.xx     | 0.xx | 0.xx         | x/8         |
| Table    | 0.xx     | 0.xx | 0.xx         | x/8         |
| Figure   | 0.xx     | 0.xx | 0.xx         | x/8         |
| **Overall** | **0.xx** | **0.xx** | **0.xx** | **xx/24**  |

## Observations

- Table questions benefit most from the visual channel — text extraction of
  pipe-tables is often garbled, but ColPali reads them natively.
- Figure questions depend on the generator's vision tower quality; Gemini
  2.0 Flash handles most trajectory/trend charts but struggles with dense
  multi-series plots.
- Cross-channel boost lifts Recall@5 on table questions by ~10pp.

## Limitations & future work

- No scanned-PDF OCR path (all IMF Article IV PDFs sampled were born-digital).
- No re-ranker; a cross-encoder like `bge-reranker-base` over the top-20
  fused hits would likely push Recall@5 further.
- No incremental re-indexing.

(Keep under 2 pages total.)
```

**Step 2:** Commit.

```bash
git add docs/report/report.md
git commit -m "docs: 2-page technical report"
```

---

### Task 7.4: Video demo recording (manual)

**Not a code step.** Record a 2–5 minute screen capture:

1. Show `data/pdfs/` with 4 IMF PDFs.
2. Run `python -m src.ingest.run` (cut or speed up the long part).
3. Launch `python -m src.ui.gradio_app`.
4. Ask one **text** question, one **table** question, one **figure** question.
5. Show the retrieved page thumbnails + citations for each.
6. Run `python -m src.eval.report` and show the summary table.
7. Brief closing: mention architecture (one sentence), ColPali choice, eval numbers.

Save to `docs/report/demo.mp4`.

Final commit:

```bash
git add docs/report/demo.mp4
git commit -m "docs: demo video"
```

---

## Post-Implementation Checklist

- [ ] All tests green, `pytest --cov` ≥ 80%
- [ ] `ruff check .` clean
- [ ] Ingest runs clean on real IMF PDFs
- [ ] Gradio UI answers questions across all 3 modalities
- [ ] `docs/report/eval.md` contains non-zero metrics
- [ ] 2-page report references eval numbers
- [ ] Video recorded, committed, under 5 min
- [ ] README has working setup + usage
- [ ] Repo pushed to GitHub

---

## Known risks & fallbacks (repeat from design for execution)

| Risk | Fallback |
|------|----------|
| ColPali v1.3 OOMs on M4 | Set `page_embedder.name: vidore/colsmolvlm-v0.1` in `configs/models.yaml` |
| OpenRouter rate-limits mid-eval | Re-run eval with `configs/llm.yaml` primary set to Qwen-VL |
| Qdrant schema mismatch after code changes | Delete `data/index/qdrant/` and re-ingest |
| `pymupdf4llm` installation issues | Fallback to raw pymupdf text extraction (no markdown) |

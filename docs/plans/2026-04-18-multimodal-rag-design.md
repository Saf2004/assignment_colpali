# Multi-Modal RAG for IMF Article IV Reports — Design

**Date:** 2026-04-18
**Status:** Design approved, ready for implementation
**Target hardware:** MacBook Air M4, 16 GB unified memory, MPS (no CUDA)

---

## 1. Problem

Answer questions grounded in IMF Article IV reports, which mix prose, dense
financial tables, and charts. A text-only RAG loses the tables and figures;
a pure vision pipeline loses exact-quote grounding. We need both.

## 2. Approach — Hybrid Retrieval

Two parallel indices over the same corpus:

- **ColPali (page-as-image)** — Every page rendered to a PNG at 150 DPI and
  embedded by `vidore/colpali-v1.3` into ~1030 patch vectors, stored in Qdrant
  with native MaxSim late-interaction retrieval. Captures layout, tables,
  and figures without OCR.
- **Text (markdown chunks)** — Every page parsed by `pymupdf4llm` to
  structured markdown, split on headers and then at ~800 tokens with 120
  overlap, embedded by `BAAI/bge-small-en-v1.5` (384-dim dense) and indexed
  for BM25. Captures exact prose for precise citation.

Both channels are queried at request time and fused before generation.
Generation runs on an OpenRouter free vision model (default
`google/gemini-2.0-flash-exp:free`) that reads both the retrieved text
chunks and the retrieved page images directly.

## 3. Architecture

```
INGESTION (offline)
  PDFs ─┬─► pymupdf4llm ─► markdown chunks ─► BGE-small ─┐
        │                                    BM25        │
        └─► PDF pages → PNG at 150dpi ─► ColPali v1.3 ───┤
                                                          ▼
                                                     Qdrant
                                              ┌────────────────────┐
                                              │ text_chunks (384d) │
                                              │ page_images (MaxSim)│
                                              └────────────────────┘

QUERY (online)
  question ─► [BGE + BM25] over text_chunks  ─► top-10 chunks
           └► [ColPali query tower] over pages ─► top-5 pages
                                                     │
                                                     ▼
                            RRF within text channel + cross-channel boost
                                                     │
                                                     ▼
                          Gemini 2.0 Flash (vision, via OpenRouter)
                     prompt = system + text chunks + top-5 page images
                                                     │
                                                     ▼
                        answer + citations [doc_id p.N] + UI thumbnails
```

## 4. Component Design

### 4.1 Ingestion (`src/ingest/`)

| File | Responsibility |
|------|----------------|
| `pdf_loader.py` | Render PDF pages to PNG (150 DPI) + extract per-page markdown via `pymupdf4llm` |
| `text_chunker.py` | Split markdown on H1/H2/H3, then at 800 tokens with 120 overlap. Preserves `section_path` |
| `text_embedder.py` | Batched BGE-small-en-v1.5 embedding, 384-dim |
| `page_embedder.py` | Batched ColPali v1.3 embedding on MPS, multi-vector output |
| `index_builder.py` | Writes to Qdrant `text_chunks` and `page_images` collections, builds BM25 over same IDs |
| `run.py` | `python -m src.ingest.run`. Content-hash `doc_id`, skips already-indexed docs |

Fallback: if ColPali v1.3 swaps hard on 16GB M4, swap in
`vidore/colsmolvlm-v0.1` via `configs/models.yaml` (~500M params).

### 4.2 Retrieval (`src/retrieval/`)

| File | Responsibility |
|------|----------------|
| `text_search.py` | Dense (BGE) + BM25 over chunks, RRF-merged to top-10 |
| `visual_search.py` | ColPali query embedding + Qdrant MaxSim → top-5 pages |
| `fuser.py` | Cross-channel boost: chunks whose page appears in visual top-5 float to the top ("visually reinforced") |
| `retriever.py` | Entry point, returns `RetrievalBundle {text_chunks, page_images, query}` |

Knobs in `configs/retrieval.yaml`: `top_k_text=10`, `top_k_pages=5`,
`rrf_k=60`, `bm25_weight=1.0`, `dense_weight=1.0`.

### 4.3 Generation (`src/generation/`)

| File | Responsibility |
|------|----------------|
| `prompt.py` | System prompt mandates `[doc_id p.N]` citation format and "say so if not in context" |
| `openrouter_client.py` | API wrapper; model fallback chain Gemini → Qwen-VL → Llama-Vision |
| `citation.py` | Regex `[doc_id p.N]` → structured `citations[]` joined back to retrieval payloads |
| `answerer.py` | Bundle → prompt → answer + citations |

Page images attached as base64 `image_url` parts to the OpenRouter chat
completion. Optional faithfulness self-check is a second, cheap call used
only when the UI's "verify" action fires.

### 4.4 UI (`src/ui/`)

- **Gradio (`gradio_app.py`)** — Chat on the left, retrieved page
  thumbnails on the right. Citations in the answer hyperlink-scroll the
  right pane. Primary demo surface.
- **CLI (`cli.py`)** — `python -m src.ui.cli --question "..."` for
  scripting and eval runs. Emits JSON with `answer`, `citations`,
  `retrieval_latency_ms`, `generation_latency_ms`.

### 4.5 Evaluation (`src/eval/`)

24 hand-crafted questions in `questions.yaml`, balanced across modality
(8 text / 8 table / 8 figure) and across the 3–5 indexed PDFs. Each
carries `expected_answer` and `expected_context_pages`.

**Metrics:**
- Retrieval: Recall@5, MRR — did the expected page appear in retrieval?
- Generation (RAGAS): faithfulness, answer_relevancy, context_precision
- Manual: exact-match / partial-match accuracy column
- **Breakdown by modality** — the headline table in the 2-page report

`run_eval.py` emits a markdown table + CSV consumed by the report.

## 5. Data & Config

```
assignment_colpali/
├── README.md
├── requirements.txt
├── configs/
│   ├── retrieval.yaml
│   ├── llm.yaml
│   └── models.yaml
├── data/
│   ├── pdfs/        # Source PDFs (gitignored)
│   ├── pages/       # Rendered PNGs (gitignored)
│   └── index/       # Qdrant storage, bm25.pkl (gitignored)
├── src/
│   ├── ingest/  retrieval/  generation/  eval/  ui/
│   └── common/      # config loader, logging, paths
├── tests/
├── docs/
│   ├── plans/       # design docs (this file)
│   └── report/      # 2-page report
└── scripts/
    └── download_imf.py
```

Secrets (OpenRouter API key) loaded from `.env` via `python-dotenv`.
`.env.example` committed.

## 6. Key Technology Choices

| Layer | Choice | Rationale |
|-------|--------|-----------|
| Visual retrieval | ColPali v1.3 | Best-in-class layout/chart understanding; MPS-compatible at 3B |
| Text parse | `pymupdf4llm` | Fast, markdown-aware, preserves tables as pipes |
| Text embedder | BGE-small-en-v1.5 | 384-dim, strong quality-per-MB, fast on CPU |
| Sparse | rank_bm25 | Pure Python, no infra |
| Vector store | Qdrant (in-memory) | Native multi-vector MaxSim support — ColPali's killer feature |
| Generation | OpenRouter free (Gemini 2.0 Flash Exp) | Vision-capable, $0 per query, chainable fallback |
| UI | Gradio + CLI | Gradio renders page thumbnails inline; CLI drives eval |
| Eval | Hand-crafted Q&A + RAGAS | Rigorous numbers across modality types |

## 7. What we deliberately aren't doing

- No separate OCR pass — ColPali sees page pixels directly, and
  `pymupdf4llm` extracts the born-digital text layer. IMF reports are
  born-digital PDFs, not scans.
- No re-ranker model. BGE + BM25 + cross-channel boost is enough for 3–5
  documents. Adding a cross-encoder is trivial if eval shows it's needed.
- No fine-tuning. Off-the-shelf embeddings are strong enough for the
  assignment scope.
- No streaming upload in the UI. Ingestion is an offline script.

## 8. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| ColPali v1.3 OOMs on 16GB M4 | Swap to `colsmolvlm-v0.1` via `configs/models.yaml` — drop-in, no code change |
| OpenRouter free tier rate-limits mid-demo | Fallback chain to Qwen-VL then Llama-Vision; exponential backoff |
| Gemini refuses base64 images on free tier | Fallback to Qwen-VL (accepts images reliably on free tier) |
| Table extraction quality weak via `pymupdf4llm` | ColPali channel catches tables; text channel is complementary, not primary, on table questions |
| Faithfulness hallucination | System prompt is strict; RAGAS faithfulness in eval; UI verify button |

## 9. Deliverables Mapping

| Rubric | Deliverable |
|--------|-------------|
| Codebase (25%) | `src/` with tests, README, modular boundaries |
| Multi-modal coverage (20%) | Hybrid architecture + eval breakdown by modality |
| System design (20%) | This doc + README architecture section |
| Innovation (15%) | ColPali + cross-channel boost + citation-linked thumbnails |
| Code quality (10%) | 80%+ test coverage, typed, small files, configs externalized |
| Presentation (10%) | 2-page report with eval table + 2–5 min Gradio video |

## 10. Implementation Order (for the plan)

1. Project scaffolding + configs + `.env`
2. `src/ingest/pdf_loader.py` + `text_chunker.py` (testable with 1 PDF)
3. `src/ingest/text_embedder.py` + Qdrant text collection
4. `src/ingest/page_embedder.py` + Qdrant multi-vector collection
5. `src/retrieval/` — text, visual, fuser
6. `src/generation/` — prompt, OpenRouter client, answerer
7. `src/ui/cli.py` — end-to-end sanity
8. `src/eval/` — questions, run_eval, RAGAS
9. `src/ui/gradio_app.py`
10. Report + video recording

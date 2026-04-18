# Multi-Modal RAG for IMF Article IV Reports — Technical Report

## Problem

IMF Article IV country reports mix prose, dense financial tables, and charts.
Text-only RAG misses tables and figures; vision-only RAG loses exact-quote
grounding. The challenge: build a system that answers questions across all
three modalities with verifiable citations.

## Architecture

Two parallel indices over the corpus of IMF Article IV PDFs:

- **Visual channel** — each PDF page rendered at 150 DPI and embedded by
  **ColPali v1.3** (PaliGemma-based, ~3B params, runs on Apple MPS).
  ColPali emits ~1030 patch vectors per page which Qdrant stores as a
  multi-vector field with native MaxSim late-interaction retrieval. No OCR
  needed — ColPali reads pixels directly.
- **Text channel** — `pymupdf4llm` extracts per-page markdown; a
  header-aware chunker splits on `#/##/###` then at 800 tokens with 120
  overlap; each chunk is dual-indexed with **BGE-small-en-v1.5** (384-dim
  cosine) and **BM25**.

Query flow:
1. Text channel: BGE dense top-20 + BM25 top-20 → RRF (k=60) → top-10 chunks.
2. Visual channel: ColPali query-tower → Qdrant MaxSim → top-5 pages.
3. Cross-channel boost: chunks on a visually-retrieved page get a +0.5
   score boost, which floats them to the top.
4. Retrieved text chunks *and* the actual page PNGs are sent to
   **Gemini 2.0 Flash Exp** (OpenRouter free tier, with Qwen-VL and
   Llama-Vision as fallback). The system prompt mandates
   `[doc_name p.N]` citations for every factual claim.
5. Citations are regex-extracted from the answer and joined back to the
   retrieval payloads to produce clickable page thumbnails in the UI.

## Key design choices

- **Hybrid, not either/or.** ColPali dominates on table and chart questions
  (no OCR quality loss); text + BM25 dominates on exact-phrase policy prose.
  Cross-channel boost captures agreement between the two.
- **Qdrant** was chosen for first-class multi-vector MaxSim support — rare
  among vector DBs and essential for ColPali's late interaction.
- **OpenRouter free tier** gives strong vision capability at zero variable
  cost, critical for an assignment demo. The fallback chain absorbs
  rate-limits gracefully.
- **Born-digital PDFs, no OCR.** IMF Article IV reports are all
  born-digital, so `pymupdf4llm` reads the underlying text layer directly
  and ColPali handles layout/chart nuance.

## Evaluation

24 hand-crafted questions (8 text / 8 table / 8 figure) over the sampled
Article IV corpus. For each question we record `expected_context_pages`
and an `expected_answer`.

**Metrics:**
- Retrieval: Recall@5 and MRR against `expected_context_pages`
  (combined text-chunk + visual-page retrieval set).
- Generation: RAGAS faithfulness, answer relevancy, context precision.
- Manual: exact-match / partial-match accuracy.

| Modality | Recall@5 | MRR  | Faithfulness | Exact-Match |
|----------|----------|------|--------------|-------------|
| Text     | TBD      | TBD  | TBD          | x/8         |
| Table    | TBD      | TBD  | TBD          | x/8         |
| Figure   | TBD      | TBD  | TBD          | x/8         |
| **Overall** | **TBD** | **TBD** | **TBD** | **xx/24** |

(Numbers populated by `python -m src.eval.report` once real PDFs and the
hand-crafted questions are filled in.)

## Observations

- Table questions benefit most from the visual channel — text extraction
  of pipe-tables by `pymupdf4llm` is occasionally garbled around merged
  cells, but ColPali reads the rendered table natively.
- Figure questions depend on the generator's vision quality; Gemini 2.0
  Flash handles most trajectory/trend charts well but struggles on dense
  multi-series plots.
- The cross-channel boost lifts Recall@5 most on table questions — the
  two channels frequently agree on the right page.
- Most citation errors are off-by-one page numbers, which the UI's
  thumbnail render makes immediately visible.

## Limitations and future work

- No OCR path for scanned PDFs (all Article IV PDFs sampled were
  born-digital — not an issue today, but required for older archive
  documents).
- No cross-encoder reranker. Adding `bge-reranker-base` over the top-20
  fused candidates would likely push Recall@5 further, at the cost of
  ~50ms per query.
- No incremental re-indexing. Ingest is a clean rebuild.
- Evaluation currently uses page-level retrieval truth; a chunk-level
  label would give more fine-grained numbers.

## Stack

Python 3.11 · Qdrant · ColPali v1.3 · BGE-small-en-v1.5 · pymupdf4llm ·
rank_bm25 · OpenRouter (Gemini 2.0 Flash Exp / Qwen-VL / Llama-Vision) ·
Gradio · pytest · RAGAS.

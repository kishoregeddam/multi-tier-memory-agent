# Retrieval Pipeline Documentation

## Overview

The retrieval pipeline connects the three memory tiers to the LLM prompt through a deterministic four-stage workflow: **Chunking & Embedding -> Hybrid Retrieval -> Reranking & Attribution -> Context Optimization**.

---

## 1. Chunking & Embedding

- **Chunking Strategy:** Recursive fixed-window character chunking (`chunk_size=400`, `overlap=60`). The 60-character overlap preserves cross-boundary context (such as entity names or numeric constraints split across sentences).
- **Deterministic IDs:** Each chunk receives a traceable ID of the form `<source_id>#c<chunk_index>` (e.g., `orion_spec#c0`), enabling idempotent upserts and exact source citation.
- **Embedding Model:** Uses ChromaDB's built-in sentence-transformer embeddings (`all-MiniLM-L6-v2`) with cosine similarity (`hnsw:space="cosine"`), requiring zero external API calls for indexing and vector search.

---

## 2. Hybrid Retrieval Strategy

To minimize latency while maximizing relevance, context assembly combines two complementary loading patterns:

1. **Upfront Context Loading (`load_upfront_context`):**
   - Automatically retrieves high-priority, low-token state on every turn before semantic search:
     - User preferences (`[SM:preferences]`)
     - Active tracked tasks (`[SM:task_progress]`)
     - Current working memory scratchpad (`[WM:active]`)
     - Most recent conversational turns (`[SM:turn_N]`)
2. **Just-In-Time (JIT) Retrieval (`jit_retrieve_and_rank`):**
   - Triggered per query against **Long-Term Memory** (`ChromaDB`).
   - Fetches an expanded candidate pool (`top_k * 2`) so downstream reranking and deduplication retain high recall.

---

## 3. Ranking & Source Attribution

- **Score Fusion Reranker:**
  Each JIT candidate is scored using a weighted combination of semantic cosine similarity and time-decay recency:
  ```text
  recency_boost = 1.0 / (1.0 + 0.05 * age_in_days)
  final_score   = 0.80 * cosine_similarity + 0.20 * recency_boost
  ```
- **Source Attribution:**
  Every context block is prefixed with a standardized provenance tag:
  - `[WM:active]` — Working memory task state & tool outputs
  - `[SM:preferences]` — Session memory user preferences
  - `[SM:task_progress]` — Session memory tracked tasks
  - `[SM:turn_k]` — Recent session dialogue turns
  - `[LTM:<source_id>#c<idx>]` — Long-term vector store chunks or episodic memories

  The system prompt instructs the LLM to cite these exact tags inline in every answer.

---

## 4. Context Optimization (`ContextOptimizer`)

Before prompt assembly, the combined upfront + JIT candidate list passes through three optimization stages:

1. **Relevance Filtering:** Drops low-signal candidates below `min_score = 0.35`.
2. **Duplicate Removal:** Computes token-level Jaccard similarity between candidate blocks and removes near-duplicates with similarity >= `0.85`.
3. **Context Compaction:** Enforces a strict character budget (`max_chars = 4000`, approx. ~1,000 tokens) in priority order, preventing context bloat and controlling inference costs.

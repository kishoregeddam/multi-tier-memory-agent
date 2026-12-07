# Context Engineering Architecture Review: Enterprise Research Assistant

**Use Case:** AI-powered research assistant for a global consulting organization supporting multi-week client engagements across distributed teams.  
**Design Goals:** Multi-source accuracy with strict explainability, multi-week continuity, strict tenant/client isolation, low token cost, and horizontal scalability.

---

## System Overview

```mermaid
flowchart LR
    User([Consultant]) --> Orch[Agent Orchestrator\nLangGraph + Checkpointer]
    Orch --> CE[Context Assembler\nBudget & Prompt Cache]

    subgraph Memory [4-Tier Memory Fabric]
        WM[Working Memory\nRedis - Ephemeral]
        SM[Session Memory\nPostgres - Engagement]
        EM[Episodic Memory\nGraph/Vector - Decisions]
        LTM[Long-Term Memory\nQdrant - Client & Firm KB]
    end

    subgraph Retrieval [Hybrid Retrieval Pipeline]
        Q[Query Rewriter] --> Search[Dense + BM25\nACL Filtered]
        Search --> RRF[RRF Fusion +\nCross-Encoder Rerank]
        RRF --> Attr[Dedupe & Citation\nTagger]
    end

    Orch <--> WM
    Orch <--> SM
    Orch --> Q
    LTM --> Search
    EM --> Search
    WM & SM & Attr --> CE
    CE --> LLM[Tiered LLM Router\nSmall / Frontier Models]
```

---

## 1. Context Engineering Strategy

Rather than stuffing raw conversation logs and full documents into the prompt, the system treats the context window as a **strictly budgeted, dynamically assembled workspace** (target cap: 16k–24k tokens per turn, even on 128k+ models, to prevent "lost-in-the-middle" degradation and control spend).

* **Deterministic Prompt Assembly Order (Cache-Optimized):**
  1. *Static Prefix (Cached):* System instructions, citation formatting rules, and client engagement charter.
  2. *Semi-Static Layer (Cached per session):* Active engagement plan, user role/preferences, and compacted session summary.
  3. *Dynamic Layer (Per-turn):* Working memory scratchpad, recent verbatim turns ($k = 4$), and ranked Just-In-Time (JIT) retrieved evidence blocks.
* **Context Optimization Pipeline:** Before LLM invocation, all candidate blocks pass through (1) **ACL & relevance filtering** (dropping scores $< 0.35$), (2) **semantic deduplication** (cosine similarity $> 0.90$), and (3) **priority-ordered token budgeting** (preserving pinned engagement facts and top-ranked evidence first).

---

## 2. Memory Architecture

| Tier | Storage Technology | Scope & Retention | Contents & Role |
| :--- | :--- | :--- | :--- |
| **Working Memory** | Redis (TTL: 1–2 hrs) | Single active task / turn | Active tool outputs, intermediate SQL/API results, scratchpad reasoning. Cleared upon task completion. |
| **Session Memory** | PostgreSQL | Multi-day / Multi-week engagement | Verbatim recent turns, rolling compacted summaries, consultant preferences, and active task checklists. |
| **Long-Term Memory** | Qdrant / Pinecone (namespaced) | Persistent (engagement & firm-wide) | Chunked client data rooms, market reports, regulatory filings, and reusable firm methodologies. |
| **Episodic Memory** | Vector Store + Knowledge Graph (Neo4j) | Cross-session / Cross-engagement | Distilled past decisions, hypotheses tested, client feedback, and "lessons learned" (e.g., *"Client rejected Option B due to EU residency rules"*). |

**Multi-Team Scaling & Isolation:** Every memory record carries mandatory metadata (`tenant_id`, `engagement_id`, `team_acl`, `classification`). Vector queries enforce **pre-filtering** on `engagement_id` and `team_acl` so confidential client data never leaks across engagements.

---

## 3. Retrieval Architecture

* **Data Sources:** Client data rooms (SharePoint/Box PDFs, Slide Decks, Excel models), internal consulting knowledge bases, structured SQL/BI warehouses, and external market feeds (news, SEC filings).
* **Ingestion & Chunking Strategy:**
  * *Layout-Aware Parsing:* Use document-intelligence parsers (e.g., Unstructured / Docling) to preserve tables, headers, and slide boundaries rather than flattening text.
  * *Hierarchical (Parent-Child) Chunking:* Index small **child chunks** (250–400 tokens, 15% overlap) for high-precision retrieval, linked to **parent sections** (1,000–1,500 tokens) or intact Markdown tables for coherent generation.
* **Embedding Strategy:** Dual-representation indexing using a high-accuracy dense model (e.g., `text-embedding-3-large` or self-hosted `BGE-M3`) paired with sparse lexical vectors (BM25 / SPLADE) to capture exact financial tickers, legal clauses, and client acronyms.
* **Vector Storage:** Horizontally sharded vector database (Qdrant or Pinecone) partitioned by `engagement_id` with HNSW indexing and scalar quantization (int8) to cut memory footprint by ~75% with minimal recall loss.
* **Retrieval Pipeline:** `Query Decomposition & Rewriting` $\rightarrow$ `ACL Pre-Filtered Hybrid Search (Top-50)` $\rightarrow$ `RRF Fusion` $\rightarrow$ `Cross-Encoder Reranking (Top-8)` $\rightarrow$ `Parent Expansion & Citation Tagging`.

---

## 4. Retrieval Optimization

* **Hybrid Retrieval:** Combines **upfront loading** (engagement brief, active plan, user preferences from Session Memory) with **Just-In-Time (JIT) retrieval** (dense + BM25 search over Long-Term and Episodic Memory triggered by query intent).
* **Reranking & Context Ranking:** Candidates from dense and sparse indices are merged via **Reciprocal Rank Fusion (RRF)**, then rescored by a cross-encoder reranker (e.g., Cohere Rerank v3 or `bge-reranker-v2-m3`). Final context ordering applies a composite score:
  $$\text{Score} = 0.70 \cdot \text{Rerank} + 0.15 \cdot \text{Recency} + 0.15 \cdot \text{SourceAuthority}$$
  (prioritizing audited client data over informal notes).
* **Source Attribution:** Every retrieved block is injected with an immutable provenance tag (e.g., `[SRC: Q3_Deck.pptx | Slide 14 | 2026-09-12]`). The LLM is constrained via system prompt and post-generation verification to attach inline citations to every factual claim; uncited claims trigger a lightweight grounding check.

---

## 5. Context Window Management

To handle engagements spanning thousands of pages without degrading accuracy:
* **Map-Reduce / Hierarchical Summarization:** When analyzing large document sets (e.g., 50 due-diligence contracts), worker agents extract structured JSON findings per document in parallel, and a synthesizer agent aggregates only the structured outputs.
* **Dynamic Token Allocation:** Reserve fixed budgets per slot (e.g., 15% system/plan, 20% session history, 55% retrieved evidence, 10% generation headroom).
* **Iterative Retrieval (Agentic RAG):** Instead of over-fetching upfront, the agent retrieves a compact initial set (Top-6) and executes targeted follow-up queries only if a confidence/coverage check identifies missing facts.

---

## 6. Long-Running Workflow Support

* **Planning Persistence:** Research engagements are represented as explicit, versioned **DAG task plans** (goals, sub-questions, owners, status) stored in PostgreSQL—never left solely in chat history.
* **External Memory (Artifacts):** Intermediate deliverables (comparison matrices, financial tables, draft memos) are written to external object storage (S3/SharePoint) and referenced in context via lightweight pointers and summaries.
* **Workflow Checkpointing:** Orchestrated via a stateful graph engine (e.g., LangGraph with Postgres checkpointer or Temporal). Every tool call and reasoning step is checkpointed, enabling pause/resume across days, human-in-the-loop (HITL) consultant approvals, and fault recovery.
* **Context Compaction:** Triggered asynchronously when session history exceeds 6,000 tokens. Older turns are distilled into structured **Episodic Memory** entries (decisions, open questions, verified facts) while raw transcripts are archived to cold storage.

---

## 7. Cost & Performance Optimization

* **Prompt Caching:** Keeping the static system prompt, engagement charter, and pinned summaries at the prefix achieves 50%–80% input token cost reduction and lower time-to-first-token (TTFT).
* **Tiered Model Routing:** Route lightweight tasks (query rewriting, intent classification, compaction, citation checking) to fast, low-cost models (e.g., Gemini Flash / GPT-4o-mini); reserve frontier reasoning models strictly for final synthesis and complex analysis.
* **Semantic & Embedding Caching:** Cache frequent firm-wide queries and document embeddings in Redis; only re-embed changed document sections via content hashing (SHA-256).
* **Latency Reduction:** Execute upfront memory loads, dense search, and BM25 search **concurrently**, and stream responses to consultants as soon as synthesis begins.

---

## 8. Risk Assessment & Mitigation

| Risk | Impact | Mitigation Strategy |
| :--- | :--- | :--- |
| **Cross-Client Data Leakage** | Severe legal & reputational breach | Mandatory metadata ACL pre-filtering at the vector DB layer; isolated namespaces per engagement; automated red-team access tests. |
| **Hallucination / Unsupported Claims** | Erodes consultant trust; client errors | Strict inline citation enforcement; automated NLI/LLM-as-a-judge grounding verifier; "insufficient evidence" refusal fallback. |
| **Stale or Conflicting Knowledge** | Decisions based on outdated figures | Document versioning with `effective_date` metadata; recency-weighted ranking; explicit conflict-flagging when two sources disagree. |
| **Context Bloat & Runaway Costs** | High latency and budget overruns | Hard per-turn token ceilings, automated async compaction, prompt caching, and per-engagement token quotas with alerting. |
| **Memory Pollution** | Wrong assumptions persist for weeks | Require consultant confirmation before promoting key hypotheses to Episodic Memory; provide a UI to inspect, edit, or delete stored memories. |
# Memory Design Documentation

## Overview

Production AI agents operating across long-running workflows cannot rely solely on a raw conversation window. Context windows are finite, expensive, and prone to "lost-in-the-middle" degradation. This agent implements a **three-tier memory architecture** paired with a **hybrid retrieval pipeline** to balance immediacy, continuity, and long-term recall.

---

## Tier 1: Working Memory (`WorkingMemory`)

- **Storage Medium:** In-memory Python dataclass.
- **Scope & Lifespan:** Single active task or execution cycle; cleared or distilled upon task completion.
- **Contents:**
  - `active_task`: Description of the current goal.
  - `workflow_state`: Structured key-value dictionary tracking step progress (e.g., `{"step": 2, "status": "validating"}`).
  - `tool_outputs`: Bounded FIFO queue (`max_tool_outputs=5`) storing recent tool execution results with timestamps.
- **Role:** Keeps immediate operational state cleanly separated from long-term knowledge and prevents stale tool outputs from polluting future sessions.

---

## Tier 2: Session Memory (`SessionMemory`)

- **Storage Medium:** Local relational database (`SQLite`).
- **Scope & Lifespan:** Persistent across turns and across separate sessions for a given `user_id`.
- **Schema:**
  - `messages (id, session_id, role, content, timestamp)`: Ordered conversational turns per session.
  - `preferences (user_id, key, value)`: Structured user preferences (e.g., `style="concise bullet points"`, `stack="Go 1.23"`).
  - `task_progress (user_id, task_id, status, notes, updated_at)`: Persistent multi-session checklist of ongoing projects and milestones.
- **Role:** Guarantees continuity when a user returns in a new session. Preferences and task progress are loaded upfront so the agent never asks the user to repeat standing instructions.

---

## Tier 3: Long-Term Memory (`LongTermMemory`)

- **Storage Medium:** Persistent vector database (`ChromaDB`, cosine distance space).
- **Scope & Lifespan:** Indefinite cross-session storage.
- **Contents:**
  - **Reference Knowledge (`doc_type="knowledge"`):** Chunked technical specs, policies, and project documents.
  - **Episodic Memories (`doc_type="episodic_memory"`):** Distilled facts, decisions, and dates extracted from past interactions.
- **Metadata Schema:** Every vector entry stores `source_id`, `chunk_index` (when chunked), `doc_type`, `user_id` (for episodic facts), and `timestamp` for recency-aware reranking and source attribution.

---

## Memory Lifecycle & Promotion Flow

1. **Active Execution:** Tool outputs and intermediate states are written to **Working Memory**.
2. **Turn Completion:** User prompts and assistant responses are persisted to **Session Memory** (`messages`), while structured updates modify `preferences` or `task_progress`.
3. **Distillation:** Durable facts (e.g., deadlines, architectural decisions) are promoted into **Long-Term Memory** as vector-indexed episodic memories.
4. **Cross-Session Recall:** On a new `session_id`, Working Memory starts fresh, Session Memory supplies upfront user preferences and task state, and Long-Term Memory supplies just-in-time semantic recall.

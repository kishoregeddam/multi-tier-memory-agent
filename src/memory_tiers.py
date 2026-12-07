import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
import chromadb


@dataclass
class WorkingMemory:
    """Tier 1: Temporary memory for active tasks, tool outputs, and workflow state."""
    active_task: Optional[str] = None
    workflow_state: Dict[str, Any] = field(default_factory=dict)
    tool_outputs: List[Dict[str, Any]] = field(default_factory=list)
    max_tool_outputs: int = 5

    def set_task(self, task: str, state: Optional[Dict[str, Any]] = None) -> None:
        self.active_task = task
        self.workflow_state = state or {"status": "in_progress"}

    def add_tool_output(self, tool_name: str, output: str) -> None:
        self.tool_outputs.append({
            "tool": tool_name,
            "output": output,
            "timestamp": time.time(),
        })
        if len(self.tool_outputs) > self.max_tool_outputs:
            self.tool_outputs.pop(0)

    def clear(self) -> None:
        self.active_task = None
        self.workflow_state = {}
        self.tool_outputs = []

    def to_context_string(self) -> str:
        if not self.active_task and not self.tool_outputs:
            return ""
        parts = []
        if self.active_task:
            parts.append(
                f"Active Task: {self.active_task} | State: {json.dumps(self.workflow_state)}"
            )
        for idx, t in enumerate(self.tool_outputs):
            parts.append(f"Tool[{idx}] {t['tool']}: {t['output']}")
        return " ; ".join(parts)


class SessionMemory:
    """Tier 2: Persistent session memory (SQLite) for history, preferences, and task progress."""
    def __init__(self, db_path: str = "session_memory.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self._init_tables()

    def _init_tables(self) -> None:
        cur = self.conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                timestamp REAL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS preferences (
                user_id TEXT,
                key TEXT,
                value TEXT,
                PRIMARY KEY (user_id, key)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS task_progress (
                user_id TEXT,
                task_id TEXT,
                status TEXT,
                notes TEXT,
                updated_at REAL,
                PRIMARY KEY (user_id, task_id)
            )
        """)
        self.conn.commit()

    def add_message(self, session_id: str, role: str, content: str) -> None:
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (session_id, role, content, time.time()),
        )
        self.conn.commit()

    def get_recent_messages(self, session_id: str, limit: int = 6) -> List[Dict[str, str]]:
        cur = self.conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        rows = cur.fetchall()[::-1]
        return [{"role": r[0], "content": r[1]} for r in rows]

    def set_preference(self, user_id: str, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO preferences (user_id, key, value) VALUES (?, ?, ?)",
            (user_id, key, value),
        )
        self.conn.commit()

    def get_preferences(self, user_id: str) -> Dict[str, str]:
        cur = self.conn.execute(
            "SELECT key, value FROM preferences WHERE user_id = ?", (user_id,)
        )
        return {k: v for k, v in cur.fetchall()}

    def update_task_progress(self, user_id: str, task_id: str, status: str, notes: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO task_progress (user_id, task_id, status, notes, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, task_id, status, notes, time.time()),
        )
        self.conn.commit()

    def get_task_progress(self, user_id: str) -> List[Dict[str, Any]]:
        cur = self.conn.execute(
            "SELECT task_id, status, notes FROM task_progress WHERE user_id = ?", (user_id,)
        )
        return [{"task_id": r[0], "status": r[1], "notes": r[2]} for r in cur.fetchall()]

    def close(self) -> None:
        self.conn.close()


class LongTermMemory:
    """Tier 3: Persistent vector store (ChromaDB) for documents and distilled memories."""
    def __init__(self, persist_dir: str = "./chroma_ltm", collection_name: str = "agent_ltm"):
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def chunk_text(text: str, chunk_size: int = 400, overlap: int = 60) -> List[str]:
        chunks, start = [], 0
        while start < len(text):
            end = start + chunk_size
            chunks.append(text[start:end].strip())
            if end >= len(text):
                break
            start += chunk_size - overlap
        return [c for c in chunks if c]

    def add_document(self, text: str, source_id: str, doc_type: str = "knowledge") -> List[str]:
        chunks = self.chunk_text(text)
        ids, metadatas = [], []
        now = time.time()
        for idx, _ in enumerate(chunks):
            chunk_id = f"{source_id}#c{idx}"
            ids.append(chunk_id)
            metadatas.append({
                "source_id": source_id,
                "chunk_index": idx,
                "doc_type": doc_type,
                "timestamp": now,
            })
        self.collection.upsert(documents=chunks, ids=ids, metadatas=metadatas)
        return ids

    def add_memory(self, fact: str, user_id: str, source_id: Optional[str] = None) -> str:
        mem_id = source_id or f"mem_{uuid.uuid4().hex[:8]}"
        self.collection.upsert(
            documents=[fact],
            ids=[mem_id],
            metadatas=[{
                "source_id": mem_id,
                "user_id": user_id,
                "doc_type": "episodic_memory",
                "timestamp": time.time(),
            }],
        )
        return mem_id

    def query(self, query_text: str, n_results: int = 8) -> List[Dict[str, Any]]:
        count = self.collection.count()
        if count == 0:
            return []
        res = self.collection.query(
            query_texts=[query_text], n_results=min(n_results, count)
        )
        results = []
        for doc, dist, meta, doc_id in zip(
            res["documents"][0], res["distances"][0], res["metadatas"][0], res["ids"][0]
        ):
            similarity = max(0.0, 1.0 - dist)
            results.append({
                "id": doc_id,
                "content": doc,
                "similarity": similarity,
                "metadata": meta,
                "source_tag": f"[LTM:{doc_id}]",
            })
        return results

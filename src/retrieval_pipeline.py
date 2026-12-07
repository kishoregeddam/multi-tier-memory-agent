import time
from typing import Any, Dict, List, Set, Tuple
from src.memory_tiers import LongTermMemory, SessionMemory, WorkingMemory


class ContextOptimizer:
    """Implements filtering, duplicate removal, and token/character-budget compaction."""
    def __init__(
        self,
        min_score: float = 0.35,
        dedup_threshold: float = 0.85,
        max_chars: int = 4000,
    ):
        self.min_score = min_score
        self.dedup_threshold = dedup_threshold
        self.max_chars = max_chars

    @staticmethod
    def _jaccard(a: str, b: str) -> float:
        set_a: Set[str] = set(a.lower().split())
        set_b: Set[str] = set(b.lower().split())
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    def optimize(
        self, candidates: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        raw_chars = sum(len(c["content"]) + len(c["source_tag"]) + 4 for c in candidates)

        # 1. Filter by minimum relevance score
        filtered = [c for c in candidates if c.get("final_score", 1.0) >= self.min_score]

        # 2. Deduplicate near-identical snippets
        deduped: List[Dict[str, Any]] = []
        for item in filtered:
            if not any(
                self._jaccard(item["content"], kept["content"]) >= self.dedup_threshold
                for kept in deduped
            ):
                deduped.append(item)

        # 3. Compact to character budget
        compacted: List[Dict[str, Any]] = []
        total_chars = 0
        for item in deduped:
            entry_len = len(item["content"]) + len(item["source_tag"]) + 4
            if total_chars + entry_len <= self.max_chars:
                compacted.append(item)
                total_chars += entry_len
            else:
                break

        stats = {
            "raw_count": len(candidates),
            "filtered_count": len(filtered),
            "deduped_count": len(deduped),
            "final_count": len(compacted),
            "raw_chars": raw_chars,
            "final_chars": total_chars,
        }
        return compacted, stats


class HybridRetriever:
    """Combines Upfront Context Loading (WM + SM) with Just-In-Time (JIT) LTM Retrieval."""
    def __init__(
        self,
        working: WorkingMemory,
        session: SessionMemory,
        ltm: LongTermMemory,
        optimizer: ContextOptimizer | None = None,
    ):
        self.working = working
        self.session = session
        self.ltm = ltm
        self.optimizer = optimizer or ContextOptimizer()

    def load_upfront_context(self, user_id: str, session_id: str) -> List[Dict[str, Any]]:
        """Always loaded: user preferences, task progress, active working memory, recent turns."""
        blocks: List[Dict[str, Any]] = []

        prefs = self.session.get_preferences(user_id)
        if prefs:
            blocks.append({
                "source_tag": "[SM:preferences]",
                "content": f"User Preferences: {prefs}",
                "final_score": 1.0,
            })

        progress = self.session.get_task_progress(user_id)
        if progress:
            blocks.append({
                "source_tag": "[SM:task_progress]",
                "content": f"Tracked Tasks: {progress}",
                "final_score": 0.98,
            })

        wm_str = self.working.to_context_string()
        if wm_str:
            blocks.append({
                "source_tag": "[WM:active]",
                "content": wm_str,
                "final_score": 0.99,
            })

        recent = self.session.get_recent_messages(session_id, limit=4)
        for idx, msg in enumerate(recent):
            blocks.append({
                "source_tag": f"[SM:turn_{idx}]",
                "content": f"{msg['role'].upper()}: {msg['content']}",
                "final_score": 0.90,
            })
        return blocks

    def jit_retrieve_and_rank(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Just-in-time semantic search + recency-weighted reranking."""
        raw_hits = self.ltm.query(query, n_results=top_k * 2)
        now = time.time()
        for hit in raw_hits:
            age_days = max(0.0, (now - hit["metadata"].get("timestamp", now)) / 86400.0)
            recency_boost = 1.0 / (1.0 + 0.05 * age_days)
            hit["final_score"] = round(0.8 * hit["similarity"] + 0.2 * recency_boost, 4)

        raw_hits.sort(key=lambda x: x["final_score"], reverse=True)
        return raw_hits[:top_k]

    def build_context(
        self, user_id: str, session_id: str, query: str
    ) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        upfront = self.load_upfront_context(user_id, session_id)
        jit = self.jit_retrieve_and_rank(query)
        combined = upfront + jit
        return self.optimizer.optimize(combined)

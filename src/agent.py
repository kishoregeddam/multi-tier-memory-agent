import os
from typing import Any, Dict, List, Optional
from openai import OpenAI
from src.memory_tiers import LongTermMemory, SessionMemory, WorkingMemory
from src.retrieval_pipeline import HybridRetriever


class MultiTierMemoryAgent:
    """Orchestrates Working, Session, and Long-Term Memory with Hybrid RAG."""
    def __init__(
        self,
        user_id: str,
        session_id: str,
        model: str = "gpt-4o-mini",
        db_path: str = "session_memory.db",
        ltm_dir: str = "./chroma_ltm",
        collection_name: str = "agent_ltm",
    ):
        self.user_id = user_id
        self.session_id = session_id
        self.model = model
        self.working = WorkingMemory()
        self.session = SessionMemory(db_path=db_path)
        self.ltm = LongTermMemory(persist_dir=ltm_dir, collection_name=collection_name)
        self.retriever = HybridRetriever(self.working, self.session, self.ltm)
        self.client = (
            OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            if os.getenv("OPENAI_API_KEY")
            else None
        )

    def start_new_session(self, new_session_id: str) -> None:
        """Switch to a new session while clearing ephemeral working memory."""
        self.session_id = new_session_id
        self.working.clear()

    def ingest_knowledge(self, text: str, source_id: str) -> List[str]:
        return self.ltm.add_document(text, source_id=source_id)

    def _generate(self, system_prompt: str, user_query: str, context_blocks: List[Dict[str, Any]]) -> str:
        if not self.client:
            tags = ", ".join(b["source_tag"] for b in context_blocks)
            top_ltm = next((b for b in context_blocks if b["source_tag"].startswith("[LTM:")), None)
            snippet = f" Top retrieved info: {top_ltm['content']} {top_ltm['source_tag']}" if top_ltm else ""
            return f"[Offline Mode] Answered query '{user_query}'. Sources loaded: {tags}.{snippet}"

        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_query},
            ],
        )
        return resp.choices[0].message.content or ""

    def chat(self, user_query: str, persist_fact: Optional[str] = None) -> Dict[str, Any]:
        # 1. Hybrid Retrieval + Context Optimization
        context_blocks, opt_stats = self.retriever.build_context(
            self.user_id, self.session_id, user_query
        )
        formatted_context = "\n".join(
            f"{b['source_tag']} {b['content']}" for b in context_blocks
        )

        system_prompt = (
            "You are a helpful AI assistant with multi-tier memory. "
            "Answer using the provided context and ALWAYS cite your sources using the exact "
            "tags provided (e.g., [LTM:doc_1#c0], [SM:preferences], [WM:active]).\n\n"
            f"--- RETRIEVED CONTEXT ---\n{formatted_context}"
        )

        # 2. Generate response
        answer = self._generate(system_prompt, user_query, context_blocks)

        # 3. Update Session Memory
        self.session.add_message(self.session_id, "user", user_query)
        self.session.add_message(self.session_id, "assistant", answer)

        # 4. Optionally distill fact into Long-Term Memory
        mem_id = None
        if persist_fact:
            mem_id = self.ltm.add_memory(persist_fact, user_id=self.user_id)

        return {
            "answer": answer,
            "sources_used": [b["source_tag"] for b in context_blocks],
            "context_count": len(context_blocks),
            "optimization_stats": opt_stats,
            "persisted_memory_id": mem_id,
        }

import json
import os
import sys
import tempfile
from typing import Any, Dict, List

# Ensure project root is on PYTHONPATH when run directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agent import MultiTierMemoryAgent


def evaluate_agent() -> Dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "eval_session.db")
        ltm_dir = os.path.join(tmpdir, "eval_chroma")

        agent = MultiTierMemoryAgent(
            user_id="eval_user",
            session_id="eval_sess_1",
            db_path=db_path,
            ltm_dir=ltm_dir,
            collection_name="eval_ltm",
        )

        # Ingest reference knowledge (including a near-duplicate to test deduplication)
        agent.ingest_knowledge(
            "Project Orion uses PostgreSQL 16 for transactional data and Redis for caching. "
            "The deployment window is every Tuesday at 02:00 UTC.",
            source_id="orion_spec",
        )
        agent.ingest_knowledge(
            "Project Orion uses PostgreSQL 16 for transactional data and Redis for caching. "
            "The deployment window is every Tuesday at 02:00 UTC.",
            source_id="orion_spec_duplicate",
        )
        agent.ingest_knowledge(
            "The Q3 budget cap for cloud infrastructure is $45,000 per month.",
            source_id="finance_q3",
        )
        agent.ingest_knowledge(
            "Security policy requires all production secrets to rotate every 90 days.",
            source_id="security_policy",
        )

        # Set persistent preference in Session 1, then switch to Session 2
        agent.session.set_preference("eval_user", "style", "concise bullet points")
        agent.session.update_task_progress("eval_user", "orion_launch", "in_progress", "DB tuning")
        agent.start_new_session("eval_sess_2")

        test_cases: List[Dict[str, str]] = [
            {"query": "What database does Project Orion use?", "expected_source": "orion_spec"},
            {"query": "When is the Orion deployment window?", "expected_source": "orion_spec"},
            {"query": "What is the monthly cloud budget cap?", "expected_source": "finance_q3"},
            {"query": "How often must production secrets be rotated?", "expected_source": "security_policy"},
        ]

        hits = 0
        pref_recalled = 0
        consistent_citations = 0
        top1_scores: List[float] = []
        raw_chars_total = 0
        final_chars_total = 0

        for tc in test_cases:
            ctx, stats = agent.retriever.build_context("eval_user", "eval_sess_2", tc["query"])
            tags = [c["source_tag"] for c in ctx]

            if any(tc["expected_source"] in t for t in tags):
                hits += 1
            if any("[SM:preferences]" in t for t in tags):
                pref_recalled += 1

            ltm_scores = [c["final_score"] for c in ctx if c["source_tag"].startswith("[LTM:")]
            if ltm_scores:
                top1_scores.append(max(ltm_scores))

            raw_chars_total += stats["raw_chars"]
            final_chars_total += stats["final_chars"]

            response = agent.chat(tc["query"])
            if any(tc["expected_source"] in src for src in response["sources_used"]):
                consistent_citations += 1

        compaction_ratio = (
            round(1.0 - (final_chars_total / raw_chars_total), 3)
            if raw_chars_total > 0
            else 0.0
        )

        agent.session.close()

        return {
            "total_queries": len(test_cases),
            "retrieval_accuracy_at_k": round(hits / len(test_cases), 3),
            "avg_top1_context_relevance": round(
                sum(top1_scores) / max(len(top1_scores), 1), 3
            ),
            "cross_session_preference_recall": round(pref_recalled / len(test_cases), 3),
            "context_compaction_ratio": compaction_ratio,
            "response_citation_consistency": round(
                consistent_citations / len(test_cases), 3
            ),
        }


if __name__ == "__main__":
    metrics = evaluate_agent()
    print(json.dumps(metrics, indent=2))

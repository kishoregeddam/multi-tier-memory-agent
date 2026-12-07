import os
import sys

# Ensure project root is on PYTHONPATH when run directly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.agent import MultiTierMemoryAgent


def run_demo() -> None:
    print("=== Multi-Tier Memory & Retrieval Agent: Multi-Session Demo ===\n")

    agent = MultiTierMemoryAgent(
        user_id="kishore",
        session_id="sess_001",
        db_path="demo_session.db",
        ltm_dir="./demo_chroma_ltm",
        collection_name="demo_ltm",
    )

    # Seed Long-Term Knowledge Base
    agent.ingest_knowledge(
        "The Billing API currently runs on Node.js 18 and handles 4,500 requests per second. "
        "All production deployments require canary rollouts with 10% initial traffic.",
        source_id="billing_architecture",
    )

    # --- SESSION 1: Onboarding & Task Initiation ---
    print("--- Session 1 (sess_001) ---")
    agent.session.set_preference("kishore", "response_style", "concise bullet points")
    agent.session.update_task_progress(
        "kishore",
        "billing_migration",
        "in_progress",
        "Migrating Billing API from Node.js 18 to Go 1.23",
    )
    agent.working.set_task("Plan Billing API cutover", {"step": 1, "owner": "platform-team"})
    agent.working.add_tool_output("load_test_tool", "Go 1.23 prototype passed 8,000 RPS.")

    res1 = agent.chat(
        "Record that our target cutover date for the Billing API migration is November 15.",
        persist_fact="Billing API Go 1.23 migration target cutover date is November 15.",
    )
    print("Agent:", res1["answer"])
    print("Sources:", res1["sources_used"])
    print()

    # --- SESSION 2: Next Day (Fresh Session ID, Working Memory Cleared) ---
    print("--- Session 2 (sess_002) ---")
    agent.start_new_session("sess_002")

    res2 = agent.chat(
        "What is our Billing API cutover date, deployment policy, and current migration status?"
    )
    print("Agent:", res2["answer"])
    print("Sources:", res2["sources_used"])
    print()

    # --- SESSION 3: Updating Progress ---
    print("--- Session 3 (sess_003) ---")
    agent.start_new_session("sess_003")
    agent.session.update_task_progress(
        "kishore",
        "billing_migration",
        "ready_for_canary",
        "Staging soak test completed with zero errors.",
    )
    res3 = agent.chat("Give me a quick status summary for the Billing API migration.")
    print("Agent:", res3["answer"])
    print("Sources:", res3["sources_used"])


if __name__ == "__main__":
    run_demo()

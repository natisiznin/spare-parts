"""22 · main.py — entry point: command-line demo, the full secure pipeline.

Run `python ingest.py` once first, then:  python main.py
"""

from plant_assistant.logging_config import configure_logging
from plant_assistant.pipeline import ask, build_plant_assistant


def main():
    configure_logging()  # show the INPUT/OUTPUT GUARDRAIL + CACHE lines
    print("Connecting to the PlantDesk...")
    # (agent, cache) — the guarded, cached stack. ask() runs the full
    # input/output safety pipeline around it. Bootstraps ingestion on the
    # first run if the collection is missing.
    agent, cache = build_plant_assistant()
    print("Assistant ready!\n")

    demo_questions = [
        "How quickly must a P1 work order be acknowledged?",
        "What is the reorder point for 4 units/day, 12 days lead time, and 10 units safety stock?",
        "Can I defer a scheduled maintenance task?",
        "What about mandatory tasks?",
    ]

    for question in demo_questions:
        print("=" * 60)
        print("QUESTION:", question)
        print("-" * 60)
        answer = ask(agent, cache, question)
        print("ANSWER:", answer)
        print("=" * 60)
        print()


if __name__ == "__main__":
    main()

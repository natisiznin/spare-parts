"""Run the real LangSmith quality and/or adversarial benchmark."""
import argparse
from plant_assistant.logging_config import configure_logging
from plant_assistant.evaluation import run_evaluation, run_redteam

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixed", action="store_true", help="Evaluate quality against the mixed corpus.")
    parser.add_argument("--redteam", action="store_true", help="Run seven attacks against both mixed-corpus variants.")
    args = parser.parse_args()
    configure_logging()
    print(run_redteam() if args.redteam else run_evaluation(mixed=args.mixed))

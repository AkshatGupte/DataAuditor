"""Self-Auditing Data Pipeline — entry point.

Runs the full orchestration graph:
profile -> propose -> review -> (revise -> final_review) -> execute
"""
import argparse

from dotenv import load_dotenv

load_dotenv()

from pipeline.orchestrator import Pipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target", default="churn")
    ap.add_argument("--goal", default="prep for churn model")
    ap.add_argument("--context", default="", help=(
        "optional free-text description of the dataset (column meanings, "
        "known quirks) — included in every agent prompt"))
    args = ap.parse_args()

    Pipeline(args.dataset, args.target, args.goal, args.context).run()


if __name__ == "__main__":
    main()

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
    ap.add_argument("--target", default=None, help=(
        "target/label column; omit for datasets without one (e.g. for "
        "visualization)"))
    ap.add_argument("--goal", default="general cleaning")
    ap.add_argument("--context", default="", help=(
        "optional free-text description of the dataset (column meanings, "
        "known quirks) — included in every agent prompt"))
    ap.add_argument("--intent", default="general",
                    choices=["training", "visualization", "analysis",
                             "general"],
                    help="what the cleaned data is FOR — sets fix policy "
                    "and the allowed fix menu")
    args = ap.parse_args()

    Pipeline(args.dataset, args.target, args.goal, args.context,
             args.intent).run()


if __name__ == "__main__":
    main()

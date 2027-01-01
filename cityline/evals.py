"""Run every eval against the real model and fail if the agent got worse. Costs a few cents.

uv run python -m cityline.evals            # the model in CITYLINE_MODEL
"""

import subprocess
import sys

from cityline import providers

SETS = {"calls": 0.9, "heldout": 0.9, "faq": 0.9, "nyc": 0.9, "abuse": 0.9, "languages": 0.9}  # tests/<name>.json -> share of calls that must be correct


def main():
    providers.load_env()
    failed = [
        name for name, minimum in SETS.items()
        if subprocess.run([sys.executable, "-m", "cityline.report", "--calls", name, "--min-correct", str(minimum)]).returncode
    ]  # fmt: skip
    sys.exit(f"Evals failed: {', '.join(failed)}" if failed else 0)


if __name__ == "__main__":
    main()

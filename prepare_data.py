"""Audit inputs, build opening-window prices and labels, and verify the panel."""

import argparse

from model_research.regime_moe_v2.config import load_config
from model_research.regime_moe_v2.workflow import PREPARATION, run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    for stage in PREPARATION:
        root = run_stage(config, stage)
        print(f"{stage}: {root}")


if __name__ == "__main__":
    main()

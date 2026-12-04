"""Fit RegimeMoE in walk-forward blocks and save held-out scores."""

import argparse

from model_research.regime_moe_v2.config import load_config
from model_research.regime_moe_v2.workflow import run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(run_stage(load_config(args.config), "train") / "scores_oos.parquet")


if __name__ == "__main__":
    main()

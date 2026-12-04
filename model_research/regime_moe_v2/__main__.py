"""Run one stage of the RegimeMoE workflow."""

import argparse

from .config import load_config
from .workflow import STAGES, run_stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=STAGES)
    args = parser.parse_args()
    print(run_stage(load_config(args.config), args.stage))


if __name__ == "__main__":
    main()

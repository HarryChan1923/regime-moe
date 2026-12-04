"""Evaluate the equal-factor baseline against the saved walk-forward MoE."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .evaluation import neutralize_scores, rank_ic_table
from .modeling import _direction_signs, walkforward_split
from .workflow import run_directory


def compare(run_dir, config):
    columns = ["signal_date", "code"]
    signal = pd.read_parquet(
        run_dir / "signal_panel.parquet",
        columns=columns + ["label_available_at", "industry", "float_market_cap"],
    )
    labels = pd.read_parquet(
        run_dir / "labels.parquet", columns=columns + ["fixed_5d_return", "entry_status"],
    )
    panel = signal.merge(labels[columns + ["fixed_5d_return"]], on=columns, how="left", validate="one_to_one")
    if not panel[columns].equals(signal[columns]):
        raise ValueError("signal panel and feature cache are not aligned")

    features = np.load(run_dir / "feature_matrix.npy", mmap_mode="r")
    if features.shape != (len(panel), len(config.factor_cols)):
        raise ValueError("feature cache dimensions do not match the supplied configuration")
    factor_ic = pd.read_parquet(run_dir / "daily_factor_ic.parquet")
    saved_scores = pd.read_parquet(run_dir / "scores_oos.parquet")
    if saved_scores[["model_id", "seed"]].drop_duplicates().shape[0] != 1:
        raise ValueError("expected one model and one seed in the v2 score file")

    daily = []
    for block, model in saved_scores.groupby("walkforward_block", sort=True):
        fit, _, test = walkforward_split(panel, pd.Timestamp(block), config.validation_days)
        fit_dates = panel.loc[fit, "signal_date"]
        eligible = panel.signal_date.isin(fit_dates.unique()) & panel.fixed_5d_return.notna()
        if eligible.sum() != len(fit):
            raise ValueError(f"factor IC cache may contain unavailable labels for {block}")
        signs = _direction_signs(factor_ic, fit_dates, config.factor_cols)
        baseline = panel.loc[test, ["signal_date", "code", "industry", "float_market_cap"]].rename(
            columns={"signal_date": "date"},
        )
        keys = ["date", "code"]
        if not baseline[keys].reset_index(drop=True).equals(model[keys].reset_index(drop=True)):
            raise ValueError(f"test rows differ from the saved MoE scores for {block}")
        baseline["score_raw"] = (features[test] * signs).mean(axis=1)
        baseline["score_neutral"] = neutralize_scores(baseline)
        if not np.array_equal(baseline.score_neutral.notna().to_numpy(), model.score_neutral.notna().to_numpy()):
            raise ValueError(f"models produced scores for different stock-dates in {block}")
        baseline["run_id"] = model.run_id.iloc[0]
        baseline["model_id"] = "B0_factor_equal"
        baseline["seed"] = model.seed.iloc[0]

        block_labels = labels.loc[labels.signal_date.isin(model.date.unique())]
        baseline_ic = rank_ic_table(baseline, block_labels)
        model_ic = rank_ic_table(model, block_labels)
        metrics = ["date", "rank_ic", "eligible_count"]
        daily.append(model_ic[metrics].merge(baseline_ic[metrics], on="date", suffixes=("_moe", "_equal"), validate="one_to_one"))

    daily = pd.concat(daily, ignore_index=True)
    if not daily.eligible_count_moe.equals(daily.eligible_count_equal):
        raise ValueError("evaluated cross-section counts differ")
    return daily


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, help="Default: the run selected by --config")
    args = parser.parse_args()
    config = load_config(args.config)
    run_dir = args.run_dir or run_directory(config)
    daily = compare(run_dir, config)
    daily.to_csv(run_dir / "equal_factor_comparison_daily.csv", index=False)
    paired = daily.dropna(subset=["rank_ic_moe", "rank_ic_equal"])
    print(f"Matched days: {len(paired)}")
    print(f"MoE mean Rank IC: {paired.rank_ic_moe.mean():.5f}")
    print(f"Equal-factor mean Rank IC: {paired.rank_ic_equal.mean():.5f}")


if __name__ == "__main__":
    main()

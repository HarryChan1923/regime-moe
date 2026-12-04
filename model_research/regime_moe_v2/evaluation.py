from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import V2Config
from .io import write_json


def neutralize_scores(frame: pd.DataFrame, score_col: str = "score_raw", min_n: int = 50) -> pd.Series:
    required = {"date", score_col, "industry", "float_market_cap"}
    missing = required - set(frame.columns)
    if missing: raise ValueError(f"neutralization missing required columns: {sorted(missing)}")
    out = pd.Series(np.nan, index=frame.index, dtype="float64")
    for _, g in frame.groupby("date", sort=False):
        cap = pd.to_numeric(g.float_market_cap, errors="coerce")
        valid = pd.to_numeric(g[score_col], errors="coerce").notna() & cap.gt(0)
        if valid.sum() < min_n: continue
        ix = g.index[valid]; y = pd.to_numeric(g.loc[ix, score_col], errors="coerce")
        y = y.clip(y.quantile(.01), y.quantile(.99)).to_numpy("float64")
        ind = g.loc[ix, "industry"].fillna("Unknown").astype(str)
        dummies = pd.get_dummies(ind, drop_first=True, dtype=float)
        X = np.column_stack([np.ones(len(ix)), np.log(cap.loc[ix].to_numpy("float64")), dummies.to_numpy()])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        out.loc[ix] = y - X @ beta
    return out


def rank_ic_table(scores: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    z = scores.merge(labels[["signal_date", "code", "fixed_5d_return", "entry_status"]],
                     left_on=["date", "code"], right_on=["signal_date", "code"], how="left", validate="one_to_one")
    rows = []
    for keys, g in z.groupby(["run_id", "model_id", "seed", "date"], sort=True):
        valid = g.score_neutral.notna() & g.fixed_5d_return.notna()
        tradable = valid & g.entry_status.eq("filled")
        rows.append({"run_id": keys[0], "model_id": keys[1], "seed": keys[2], "date": keys[3],
                     "rank_ic": g.loc[valid, "score_neutral"].corr(g.loc[valid, "fixed_5d_return"], method="spearman") if valid.sum() >= 3 else np.nan,
                     "raw_rank_ic": g.loc[valid, "score_raw"].corr(g.loc[valid, "fixed_5d_return"], method="spearman") if valid.sum() >= 3 else np.nan,
                     "tradable_rank_ic": g.loc[tradable, "score_neutral"].corr(g.loc[tradable, "fixed_5d_return"], method="spearman") if tradable.sum() >= 3 else np.nan,
                     "eligible_count": int(valid.sum()), "tradable_count": int(tradable.sum())})
    return pd.DataFrame(rows)


@dataclass
class Position:
    shares: float
    due_date: pd.Timestamp
    signal_date: pd.Timestamp
    entry_date: pd.Timestamp
    entry_tr_price: float
    target_weight: float
    delayed: bool = False
    delay_reason: str | None = None


@dataclass
class Sleeve:
    cash: float = .2
    positions: dict[str, Position] = field(default_factory=dict)


def _metrics(d: pd.DataFrame, value_col: str, initial: float = 1.0) -> dict:
    if d.empty: return {}
    nav = d[value_col] / initial
    r = nav.pct_change().fillna(0)
    years = max(len(d) / 252.0, 1 / 252)
    peak = nav.cummax(); dd = nav / peak - 1
    return {"final_nav": float(nav.iloc[-1]), "cagr": float(nav.iloc[-1] ** (1 / years) - 1) if nav.iloc[-1] > 0 else -1.0,
            "sharpe": float(r.mean() / r.std(ddof=1) * np.sqrt(252)) if r.std(ddof=1) else None,
            "max_drawdown": float(dd.min()), "eval_days": int(len(d))}


def simulate_five_sleeves(selections: pd.DataFrame, prices: pd.DataFrame, cost_bps: float,
                          model_id: str, seed: int, top_pct: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fixed-share, five-sleeve ledger with fail-closed entry and delayed exits."""
    p = prices.copy(); p["date"] = pd.to_datetime(p.date); p["code"] = p.code.astype(str)
    # Materialize one indexed frame per date once.  Filtering the complete
    # price table inside the daily loop makes every scenario quadratic in the
    # number of price rows and is prohibitively slow for the full sample.
    price_by_date = {
        pd.Timestamp(day): group.set_index("code").sort_index()
        for day, group in p.groupby("date", sort=True)
    }
    dates = pd.DatetimeIndex(sorted(price_by_date))
    sel = {pd.Timestamp(k): g.sort_values(["score_neutral", "code"], ascending=[False, True])
           for k, g in selections.groupby("signal_date", sort=True)}
    cal_pos = {d: i for i, d in enumerate(dates)}
    sleeves = [Sleeve() for _ in range(5)]; last_price: dict[str, float] = {}
    trades, pos_rows, daily, cohorts = [], [], [], []
    for di, date in enumerate(dates):
        dayp = price_by_date.get(pd.Timestamp(date))
        if dayp is None:
            dayp = p.iloc[0:0].set_index("code")
        trade_start = len(trades)
        signal_date = dates[di - 1] if di else None
        reb_sid = di % 5 if signal_date in sel else None
        chosen = None
        desired_codes: set[str] = set()
        if reb_sid is not None:
            ranked = sel[signal_date]
            n = max(1, int(math.ceil(len(ranked) * top_pct)))
            chosen = ranked.head(n)
            desired_codes = set(chosen.code.astype(str))
        # Only marks needed by current positions and today's candidates are
        # required for the ledger.  Updating every stock's price on every day
        # needlessly scans the full market history for each scenario.
        needed_codes = set(desired_codes)
        for sleeve in sleeves:
            needed_codes.update(sleeve.positions)
        if needed_codes:
            marks = dayp.reindex(list(needed_codes))["tr_price"].dropna()
            last_price.update({str(code): float(price) for code, price in marks.items()})
        # Retry every overdue sell. A due holding selected again is reconciled
        # below as a net trade, avoiding an artificial sell-and-buy round trip.
        for sid, sleeve in enumerate(sleeves):
            for code, pos in list(sleeve.positions.items()):
                if date < pos.due_date: continue
                if sid == reb_sid and code in desired_codes:
                    continue
                row = dayp.loc[code] if code in dayp.index else None
                if row is None or row.sell_status != "filled" or pd.isna(row.tr_price):
                    pos.delayed = True; pos.delay_reason = None if row is None else str(row.sell_status)
                    continue
                gross = pos.shares * float(row.tr_price); fee = gross * cost_bps / 10000
                sleeve.cash += gross - fee
                trades.append({"date": date, "sleeve": sid, "code": code, "side": "sell", "notional": gross,
                               "fee": fee, "status": "filled", "reason": pos.delay_reason, "model_id": model_id,
                               "seed": seed, "top_pct": top_pct, "cost_bps": cost_bps})
                cohorts.append({"signal_date": pos.signal_date, "code": code, "entry_date": pos.entry_date,
                                "scheduled_exit_date": pos.due_date, "actual_exit_date": date,
                                "holding_trade_days": cal_pos[date] - cal_pos[pos.entry_date], "delay_reason": pos.delay_reason,
                                "realized_holding_return": float(row.tr_price) / pos.entry_tr_price - 1,
                                "model_id": model_id, "seed": seed, "top_pct": top_pct, "cost_bps": cost_bps,
                                "resolution_status": "sold"})
                del sleeve.positions[code]
        # Signal t enters on t+1; sleeve is selected by entry-day ordinal.
        if reb_sid is not None:
            sid = reb_sid; sleeve = sleeves[sid]
            equity = sleeve.cash + sum(pos.shares * last_price.get(code, pos.entry_tr_price) for code, pos in sleeve.positions.items())
            target_notional = equity / n
            due_date = dates[di + 5] if di + 5 < len(dates) else pd.NaT
            for _, pick in chosen.iterrows():
                code = str(pick.code); row = dayp.loc[code] if code in dayp.index else None
                status = "missing_market_data" if row is None else str(row.buy_status)
                if status != "filled" or pd.isna(due_date):
                    trades.append({"date": date, "sleeve": sid, "code": code, "side": "buy", "notional": 0.0,
                                   "fee": 0.0, "status": status, "reason": status, "model_id": model_id,
                                   "seed": seed, "top_pct": top_pct, "cost_bps": cost_bps})
                    continue
                price = float(row.tr_price); current = sleeve.positions.get(code)
                current_value = 0.0 if current is None else current.shares * price
                if current is not None and current.delayed and row.sell_status != "filled":
                    continue
                # Reduce an overlapping holding only when the exit window is sellable.
                if current is not None and current_value > target_notional:
                    if row.sell_status == "filled":
                        gross_sell = current_value - target_notional; fee_sell = gross_sell * cost_bps / 10000
                        current.shares -= gross_sell / price; sleeve.cash += gross_sell - fee_sell
                        trades.append({"date": date, "sleeve": sid, "code": code, "side": "sell", "notional": gross_sell,
                                       "fee": fee_sell, "status": "filled", "reason": "net_rebalance", "model_id": model_id,
                                       "seed": seed, "top_pct": top_pct, "cost_bps": cost_bps})
                        current_value = target_notional
                    else:
                        current.delayed = True; current.delay_reason = str(row.sell_status)
                        continue
                want = max(0.0, target_notional - current_value)
                affordable = sleeve.cash / (1 + cost_bps / 10000)
                gross = min(want, affordable); fee = gross * cost_bps / 10000
                if gross <= 0:
                    if current is not None:
                        current.due_date = due_date; current.signal_date = signal_date; current.target_weight = 1 / n
                    continue
                shares = gross / price; sleeve.cash -= gross + fee
                if current is None:
                    sleeve.positions[code] = Position(shares, due_date, signal_date, date, price, 1 / n)
                else:
                    current.shares += shares; current.due_date = due_date; current.signal_date = signal_date
                    current.entry_date = date; current.entry_tr_price = price; current.target_weight = 1 / n
                trades.append({"date": date, "sleeve": sid, "code": code, "side": "buy", "notional": gross,
                               "fee": fee, "status": "filled", "reason": None, "model_id": model_id,
                               "seed": seed, "top_pct": top_pct, "cost_bps": cost_bps})
        total_cash = sum(s.cash for s in sleeves); stale = 0; market_value = 0.0
        for sid, sleeve in enumerate(sleeves):
            for code, pos in sleeve.positions.items():
                mark = last_price.get(code, pos.entry_tr_price)
                if code not in dayp.index or pd.isna(dayp.loc[code].tr_price): stale += 1
                market_value += pos.shares * mark
                pos_rows.append({"date": date, "sleeve": sid, "code": code, "shares": pos.shares, "mark_tr_price": mark,
                                 "market_value": pos.shares * mark, "cash": sleeve.cash, "scheduled_exit_date": pos.due_date,
                                 "delayed": pos.delayed, "stale_mark": code not in dayp.index or pd.isna(dayp.loc[code].tr_price),
                                 "model_id": model_id, "seed": seed, "top_pct": top_pct, "cost_bps": cost_bps})
        equity = total_cash + market_value
        # Only inspect trades emitted during this date; the previous version
        # rescanned the entire growing trade ledger on every date.
        day_trades = [x for x in trades[trade_start:] if x["status"] == "filled"]
        daily.append({"date": date, "model_id": model_id, "seed": seed, "top_pct": top_pct, "cost_bps": cost_bps,
                      "equity": equity, "cash": total_cash, "market_value": market_value, "stale_positions": stale,
                      "turnover": sum(x["notional"] for x in day_trades) / max(equity, 1e-12),
                      "fees": sum(x["fee"] for x in day_trades)})
    d = pd.DataFrame(daily); d["daily_return"] = d.equity.pct_change().fillna(0); d["nav"] = d.equity
    for sleeve in sleeves:
        for code, pos in sleeve.positions.items():
            cohorts.append({"signal_date": pos.signal_date, "code": code, "entry_date": pos.entry_date,
                            "scheduled_exit_date": pos.due_date, "actual_exit_date": pd.NaT,
                            "holding_trade_days": np.nan, "delay_reason": pos.delay_reason,
                            "realized_holding_return": np.nan, "model_id": model_id, "seed": seed,
                            "top_pct": top_pct, "cost_bps": cost_bps, "resolution_status": "open_at_sample_end"})
    return d, pd.DataFrame(trades), pd.DataFrame(pos_rows), pd.DataFrame(cohorts)


def evaluate_all(cfg: V2Config, out_dir: str | Path) -> None:
    root = Path(out_dir); scores = pd.read_parquet(root / "scores_oos.parquet")
    labels = pd.read_parquet(root / "labels.parquet"); prices = pd.read_parquet(root / "execution_prices.parquet")
    ic = rank_ic_table(scores, labels); ic.to_parquet(root / "rank_ic_daily.parquet", index=False)
    all_daily, all_trades, all_pos, all_cohort, metric_rows = [], [], [], [], []
    # Same-universe, same-execution benchmark. It uses every signal-date name
    # with deterministic code ordering and the identical ledger.
    base_names = scores[["date", "code"]].drop_duplicates().rename(columns={"date": "signal_date"})
    base_names["score_neutral"] = 0.0
    benchmark_daily = {}
    for bps in cfg.costs_bps:
        bd, _, _, _ = simulate_five_sleeves(base_names, prices, bps, "MA3800_equal", -1, 1.0)
        benchmark_daily[bps] = bd[["date", "equity", "daily_return"]].rename(columns={"equity": "benchmark_equity", "daily_return": "benchmark_return"})
    for (model, seed), g in scores.groupby(["model_id", "seed"]):
        sg = g.rename(columns={"date": "signal_date"})
        for pct in cfg.top_pcts:
            for bps in cfg.costs_bps:
                d, t, p, c = simulate_five_sleeves(sg, prices, bps, str(model), int(seed), pct)
                d = d.merge(benchmark_daily[bps], on="date", how="left", validate="one_to_one")
                d["relative_nav"] = d.nav / d.benchmark_equity
                d["excess_return"] = d.daily_return - d.benchmark_return
                all_daily.append(d); all_trades.append(t); all_pos.append(p); all_cohort.append(c)
                m = _metrics(d, "equity")
                er=d.excess_return.dropna();m["information_ratio"]=float(er.mean()/er.std(ddof=1)*np.sqrt(252)) if er.std(ddof=1) else None
                m["relative_final_nav"]=float(d.relative_nav.iloc[-1]);m["avg_turnover"]=float(d.turnover.mean());m["total_fees"]=float(d.fees.sum())
                m.update(model_id=model, seed=int(seed), top_pct=pct, cost_bps=bps)
                metric_rows.append(m)
    pd.concat(all_daily, ignore_index=True).to_parquet(root / "portfolio_daily.parquet", index=False)
    pd.concat(all_trades, ignore_index=True).to_parquet(root / "trades.parquet", index=False)
    pd.concat(all_pos, ignore_index=True).to_parquet(root / "positions_daily.parquet", index=False)
    cohort=pd.concat(all_cohort, ignore_index=True)
    cohort=cohort.merge(labels[["signal_date","code","fixed_5d_return","entry_status","scheduled_exit_status"]],
                        on=["signal_date","code"],how="left",validate="many_to_one")
    cohort.to_parquet(root / "cohort_returns.parquet", index=False)
    summary = ic.groupby(["model_id", "seed"]).agg(mean_rank_ic=("rank_ic", "mean"), rank_ir=("rank_ic", lambda x: x.mean()/x.std(ddof=1)),
                                                        raw_rank_ic=("raw_rank_ic", "mean"), tradable_rank_ic=("tradable_rank_ic", "mean")).reset_index()
    write_json(root / "metrics.json", {"ranking": summary.to_dict("records"), "portfolio": metric_rows,
                                        "rank_ir_definition": "mean daily IC / std daily IC; not annualized"})

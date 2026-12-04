from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import V2Config
from .io import file_record, write_json


PRICE_REQUIRED = {"date", "code", "open5m_vwap_raw", "adj_factor", "tr_price", "window_low", "window_high",
                  "window_volume", "window_amount", "bar_count", "data_status", "limit_status", "up_limit",
                  "down_limit", "no_price_limit", "buy_status", "sell_status"}
LIMIT_REQUIRED = {"date", "code", "up_limit", "down_limit", "no_price_limit", "limit_status"}


def normalize_code(s: pd.Series) -> pd.Series:
    return s.astype(str).str.upper().str.replace(".0", "", regex=False)


def _calendar(cfg: V2Config) -> pd.DatetimeIndex:
    d = pd.read_parquet(cfg.calendar_path)
    col = "date" if "date" in d else d.columns[0]
    return pd.DatetimeIndex(pd.to_datetime(d[col], errors="coerce").dropna().dt.normalize().unique()).sort_values()


def _zip_members(root: str | Path, start: str | None, end: str | None):
    lo = pd.Timestamp(start).year if start else -9999
    hi = pd.Timestamp(end).year if end else 9999
    for zpath in sorted(Path(root).glob("*.zip")):
        try: year = int(zpath.stem)
        except ValueError: continue
        if lo <= year <= hi:
            with zipfile.ZipFile(zpath) as zf:
                for name in sorted(n for n in zf.namelist() if n.lower().endswith(".parquet")):
                    yield zpath, name, zf.read(name)


def _read_parquet_bytes(raw: bytes, columns: list[str] | None = None) -> pd.DataFrame:
    return pq.read_table(io.BytesIO(raw), columns=columns).to_pandas()


def audit_data(cfg: V2Config, out_dir: str | Path) -> dict:
    sources = [cfg.signal_panel, cfg.calendar_path, cfg.stock_basic_path, cfg.factor_manifest]
    if cfg.execution_price_source == "validated_open5m_cache": sources += [cfg.open5m_cache_path, cfg.stock_profile_path]
    minute_zips = sorted(Path(cfg.minute_root).glob("*.zip"))
    daily_zips = sorted(Path(cfg.daily_price_root).glob("*.zip"))
    records, errors = [], []
    for path in [*sources, *minute_zips, *daily_zips]:
        try: records.append(file_record(path))
        except Exception as e: errors.append({"path": str(path), "error": str(e)})
    limit_exists = Path(cfg.limit_price_path).exists()
    if limit_exists:
        records.append(file_record(cfg.limit_price_path))
        cols = set(pq.ParquetFile(cfg.limit_price_path).schema.names)
        if not LIMIT_REQUIRED.issubset(cols):
            errors.append({"path": cfg.limit_price_path, "error": f"missing columns {sorted(LIMIT_REQUIRED-cols)}"})
    elif cfg.limit_price_mode == "authoritative_table":
        errors.append({"path": cfg.limit_price_path, "error": "historical authoritative limit-price table missing"})
    panel_cols = set(pq.ParquetFile(cfg.signal_panel).schema.names)
    missing_panel = sorted({"date", "code", "industry", "float_market_cap", *cfg.factor_cols} - panel_cols)
    if missing_panel: errors.append({"path": cfg.signal_panel, "error": f"missing signal columns {missing_panel}"})
    obj = {
        "status": "ok" if not errors else "blocked", "config_hash": cfg.config_hash(),
        "sample_classification": cfg.research_sample_label,
        "contracts": {"minute_bar_semantics": cfg.minute_bar_semantics, "vwap_interval": f"[{cfg.vwap_start},{cfg.vwap_end_exclusive})",
                      "volume_unit": cfg.volume_unit, "amount_unit": cfg.amount_unit, "adjustment": "open5m_vwap_raw * adj_factor",
                      "code_normalization": "uppercase string; preserve exchange suffix",
                      "limit_price_mode": cfg.limit_price_mode,
                      "inferred_limit_contract": "reference pre_close + board/date candidates + all five bars locked at candidate price",
                      "limit_filter_disabled": cfg.limit_price_mode == "disabled",
                      "execution_price_source": cfg.execution_price_source},
        "sources": records, "errors": errors,
    }
    write_json(Path(out_dir) / "data_audit.json", obj)
    return obj


def build_execution_prices(cfg: V2Config, out_dir: str | Path) -> pd.DataFrame:
    limit_path = Path(cfg.limit_price_path)
    limits = None
    if cfg.limit_price_mode == "authoritative_table":
        if not limit_path.exists():
            raise FileNotFoundError("authoritative historical limit-price table is required")
        limits = pd.read_parquet(limit_path)
        missing = LIMIT_REQUIRED - set(limits.columns)
        if missing: raise ValueError(f"limit table missing columns: {sorted(missing)}")
        limits = limits[list(LIMIT_REQUIRED)].copy()
        limits["date"] = pd.to_datetime(limits.date).dt.normalize(); limits["code"] = normalize_code(limits.code)
        if limits.duplicated(["date", "code"]).any(): raise ValueError("duplicate date/code in limit table")

    manifest=json.loads(Path(cfg.factor_manifest).read_text(encoding="utf-8"))
    data_start=manifest.get("date_min", "2017-01-01")
    if cfg.execution_price_source == "validated_open5m_cache":
        return _build_from_open5m_cache(cfg, out_dir, limits)
    daily_parts = []
    for _, _, raw in _zip_members(cfg.daily_price_root, data_start, cfg.oos_end):
        x = _read_parquet_bytes(raw, ["date", "code", "pre_close", "adj_factor", "vol", "amount"])
        daily_parts.append(x)
    daily = pd.concat(daily_parts, ignore_index=True)
    daily["date"] = pd.to_datetime(daily.date).dt.normalize(); daily["code"] = normalize_code(daily.code)
    daily = daily.rename(columns={"vol": "daily_volume", "amount": "daily_amount"})

    rows = []
    t0, t1 = pd.Timestamp(cfg.vwap_start).time(), pd.Timestamp(cfg.vwap_end_exclusive).time()
    for _, member, raw in _zip_members(cfg.minute_root, data_start, cfg.oos_end):
        x = _read_parquet_bytes(raw, ["code", "trade_time", "open", "high", "low", "close", "vol", "amount", "date"])
        x["trade_time"] = pd.to_datetime(x.trade_time, errors="coerce")
        tt = x.trade_time.dt.time
        mask = (tt >= t0) & (tt < t1) if cfg.minute_bar_semantics == "start_labeled" else (tt > t0) & (tt <= t1)
        w = x.loc[mask].copy()
        if w.empty: continue
        vol_mult = 100.0 if cfg.volume_unit == "hands" else 1.0
        amt_mult = 1000.0 if cfg.amount_unit == "thousand_yuan" else 1.0
        w["vol_shares"] = pd.to_numeric(w.vol, errors="coerce") * vol_mult
        w["amount_yuan"] = pd.to_numeric(w.amount, errors="coerce") * amt_mult
        date = pd.to_datetime(str(member)[:8], format="%Y%m%d", errors="coerce")
        g = w.groupby("code", sort=False).agg(
            window_open=("open", "first"), window_high=("high", "max"), window_low=("low", "min"),
            window_close=("close", "last"), window_volume=("vol_shares", "sum"), window_amount=("amount_yuan", "sum"),
            bar_count=("trade_time", "nunique"),
        ).reset_index()
        g["date"] = date
        g["open5m_vwap_raw"] = g.window_amount / g.window_volume.replace(0, np.nan)
        rows.append(g)
    win = pd.concat(rows, ignore_index=True)
    win["code"] = normalize_code(win.code)
    out = daily.merge(win, on=["date", "code"], how="left", validate="one_to_one")
    if limits is not None:
        out = out.merge(limits, on=["date", "code"], how="left", validate="one_to_one")
    elif cfg.limit_price_mode == "infer_from_reference_and_open5m":
        out = _infer_limit_candidates(out, cfg)
    else:
        out["up_limit"]=np.nan;out["down_limit"]=np.nan;out["no_price_limit"]=True
        out["limit_status"]="filter_disabled"
    out["tr_price"] = out.open5m_vwap_raw * pd.to_numeric(out.adj_factor, errors="coerce")
    out["data_status"] = np.select([
        out.limit_status.isna(), out.daily_volume.fillna(0).eq(0), out.bar_count.fillna(0).eq(5), out.bar_count.notna()
    ], ["limit_status_unknown", "confirmed_no_trade", "complete", "incomplete_window"], default="missing_market_data")
    def cents(s): return np.rint(pd.to_numeric(s, errors="coerce") * 100).astype("Int64")
    lowc, highc, upc, downc = map(cents, [out.window_low, out.window_high, out.up_limit, out.down_limit])
    known_limit = out.limit_status.isin(["known", "inferred_candidates"]) & ~out.no_price_limit.fillna(False)
    if cfg.limit_price_mode == "disabled":
        out["all_window_limit_up"]=False;out["all_window_limit_down"]=False;out["touched_limit_up"]=False
    elif "matched_up_candidate" in out:
        out["all_window_limit_up"] = known_limit & out.matched_up_candidate & lowc.eq(highc) & out.bar_count.eq(5)
        out["all_window_limit_down"] = known_limit & out.matched_down_candidate & lowc.eq(highc) & out.bar_count.eq(5)
        out["touched_limit_up"] = known_limit & out.touched_up_candidate & out.bar_count.eq(5)
    else:
        out["all_window_limit_up"] = known_limit & lowc.eq(upc) & highc.eq(upc) & out.bar_count.eq(5)
        out["all_window_limit_down"] = known_limit & lowc.eq(downc) & highc.eq(downc) & out.bar_count.eq(5)
        out["touched_limit_up"] = known_limit & highc.eq(upc) & out.bar_count.eq(5)
    normal = out.data_status.eq("complete") & out.open5m_vwap_raw.notna()
    out["buy_status"] = np.select([out.all_window_limit_up, normal], ["blocked_limit_up", "filled"], default=out.data_status)
    out["sell_status"] = np.select([out.all_window_limit_down, normal], ["blocked_limit_down", "filled"], default=out.data_status)
    if "matched_limit_rate" not in out: out["matched_limit_rate"] = np.nan
    bad_vwap = normal & ((out.open5m_vwap_raw < out.window_low - 1e-6) | (out.open5m_vwap_raw > out.window_high + 1e-6))
    if bad_vwap.any(): raise ValueError(f"VWAP outside window low/high for {int(bad_vwap.sum())} rows")
    cols = sorted(PRICE_REQUIRED | {"pre_close", "window_open", "window_close", "daily_volume", "daily_amount", "all_window_limit_up", "all_window_limit_down", "touched_limit_up", "matched_limit_rate"})
    out = out[cols].sort_values(["date", "code"]).reset_index(drop=True)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out.to_parquet(Path(out_dir) / "execution_prices.parquet", index=False, compression="zstd")
    return out


def _build_from_open5m_cache(cfg: V2Config, out_dir: str | Path, limits: pd.DataFrame | None) -> pd.DataFrame:
    """Use the repository's pre-aggregated amount/volume Open5m VWAP cache.

    This path is valid only when limit filtering is disabled because the cache
    has no five individual bars. Presence of a finite cached VWAP plus positive
    daily volume is treated as a confirmed tradable opening window.
    """
    if cfg.limit_price_mode != "disabled":
        raise ValueError("validated_open5m_cache is allowed only with limit filtering disabled")
    v=pd.read_parquet(cfg.open5m_cache_path,columns=["date","code","open5m_vwap_raw"])
    p=pd.read_parquet(cfg.stock_profile_path,columns=["date","code","close","adj_factor","vol","amount"])
    for x in (v,p): x["date"]=pd.to_datetime(x.date).dt.normalize();x["code"]=normalize_code(x.code)
    p=p.sort_values(["code","date"]);p["pre_close"]=p.groupby("code",sort=False).close.shift(1)
    out=p.merge(v,on=["date","code"],how="left",validate="one_to_one").rename(columns={"vol":"daily_volume","amount":"daily_amount"})
    ok=out.open5m_vwap_raw.notna() & pd.to_numeric(out.daily_volume,errors="coerce").gt(0)
    out["window_open"]=out.open5m_vwap_raw;out["window_high"]=out.open5m_vwap_raw
    out["window_low"]=out.open5m_vwap_raw;out["window_close"]=out.open5m_vwap_raw
    out["window_volume"]=np.where(ok,np.nan,0.0);out["window_amount"]=np.where(ok,np.nan,0.0)
    out["bar_count"]=np.where(ok,5,0);out["data_status"]=np.where(ok,"complete_cached","confirmed_no_trade")
    out["tr_price"]=out.open5m_vwap_raw*pd.to_numeric(out.adj_factor,errors="coerce")
    out["up_limit"]=np.nan;out["down_limit"]=np.nan;out["no_price_limit"]=True;out["limit_status"]="filter_disabled"
    out["all_window_limit_up"]=False;out["all_window_limit_down"]=False;out["touched_limit_up"]=False
    out["matched_limit_rate"]=np.nan
    out["buy_status"]=np.where(ok,"filled","confirmed_no_trade");out["sell_status"]=np.where(ok,"filled","confirmed_no_trade")
    cols=sorted(PRICE_REQUIRED|{"pre_close","window_open","window_close","daily_volume","daily_amount","all_window_limit_up","all_window_limit_down","touched_limit_up","matched_limit_rate"})
    out=out[cols].sort_values(["date","code"]).reset_index(drop=True)
    Path(out_dir).mkdir(parents=True,exist_ok=True);out.to_parquet(Path(out_dir)/"execution_prices.parquet",index=False,compression="zstd")
    return out


def _round_tick(values: pd.Series) -> pd.Series:
    """A-share positive prices rounded half-up to the ¥0.01 tick."""
    x=pd.to_numeric(values,errors="coerce")
    return np.floor(x*100+0.5)/100


def _infer_limit_candidates(out: pd.DataFrame, cfg: V2Config) -> pd.DataFrame:
    """Infer a blocked board from observable pre-close and five-minute prints.

    Historical ST membership is not available locally. We therefore do not
    assign ST ex ante: 5%, board-normal 10/20/30%, and legacy IPO 44% are
    candidate barriers. A block is declared only when all five valid bars are
    locked at an exactly tick-rounded candidate. Varying prices are tradable.
    """
    z=out.copy(); code=z.code.astype(str).str.split(".").str[0]
    basic=pd.read_parquet(cfg.stock_basic_path,columns=["code","list_date"])
    basic["code"]=normalize_code(basic.code);basic["list_date"]=pd.to_datetime(basic.list_date,errors="coerce").dt.normalize()
    z=z.merge(basic,on="code",how="left",validate="many_to_one")
    cal=_calendar(cfg); list_ix=np.searchsorted(cal.values,z.list_date.values); date_ix=np.searchsorted(cal.values,z.date.values)
    z["listed_trade_day"] = date_ix-list_ix+1
    star=code.str.startswith("688"); chinext=code.str.startswith(("300","301")); bj=code.str.startswith(("4","8","92"))
    registered_main=(~star&~chinext&~bj)&z.list_date.ge(pd.Timestamp("2023-04-10"))
    z["no_price_limit"]=(star|chinext|registered_main)&z.listed_trade_day.between(1,5) | (bj&z.listed_trade_day.eq(1))
    primary=np.where(bj,.30,np.where(star,.20,np.where(chinext & z.date.ge(pd.Timestamp("2020-08-24")),.20,.10)))
    pc=pd.to_numeric(z.pre_close,errors="coerce");low=_round_tick(z.window_low);high=_round_tick(z.window_high)
    rates=np.array([.05,.10,.20,.30,.44],dtype=float)
    up=np.column_stack([_round_tick(pc*(1+r)).to_numpy() for r in rates]);down=np.column_stack([_round_tick(pc*(1-r)).to_numpy() for r in rates])
    lo=low.to_numpy()[:,None];hi=high.to_numpy()[:,None]
    mup=(lo==up)&(hi==up);mdn=(lo==down)&(hi==down);touch=(hi==up)
    # A candidate is allowed if it is the board rate, the unknown historical
    # ST 5% rate, or the legacy first-listing-day 44% ceiling.
    allowed=np.isclose(rates[None,:],primary[:,None]) | np.isclose(rates[None,:],.05)
    legacy_first=(~registered_main)&(~star)&(~chinext)&(~bj)&z.listed_trade_day.eq(1).to_numpy()
    allowed[:,4]=legacy_first
    mup &= allowed; mdn &= allowed; touch &= allowed
    z["matched_up_candidate"]=mup.any(axis=1);z["matched_down_candidate"]=mdn.any(axis=1);z["touched_up_candidate"]=touch.any(axis=1)
    which=np.where(mup.any(axis=1),mup.argmax(axis=1),np.where(mdn.any(axis=1),mdn.argmax(axis=1),-1))
    z["matched_limit_rate"]=np.where(which>=0,rates[np.maximum(which,0)],np.nan)
    z["up_limit"]=_round_tick(pc*(1+primary));z["down_limit"]=_round_tick(pc*(1-primary))
    z["limit_status"]=np.where(pc.gt(0),"inferred_candidates","reference_price_unknown")
    return z.drop(columns=["list_date","listed_trade_day"])


def build_labels(cfg: V2Config, out_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = pd.read_parquet(Path(out_dir) / "execution_prices.parquet")
    cal = _calendar(cfg)
    mapping = pd.DataFrame({"signal_date": cal})
    mapping["entry_date"] = mapping.signal_date.shift(-1)
    mapping["scheduled_exit_date"] = mapping.signal_date.shift(-(cfg.horizon + 1))
    mapping["label_available_at"] = mapping.scheduled_exit_date
    signal_cols = ["date", "code", "industry", "float_market_cap", "mcap_rank_desc", *cfg.factor_cols]
    signal = pd.read_parquet(cfg.signal_panel, columns=list(dict.fromkeys(signal_cols)))
    signal["date"] = pd.to_datetime(signal.date).dt.normalize(); signal["code"] = normalize_code(signal.code)
    signal = signal[pd.to_numeric(signal.mcap_rank_desc, errors="coerce") <= cfg.universe_size].copy()
    signal = signal.rename(columns={"date": "signal_date"}).merge(mapping, on="signal_date", how="left", validate="many_to_one")
    signal = signal.sort_values(["signal_date", "code"]).reset_index(drop=True)
    signal.to_parquet(Path(out_dir) / "signal_panel.parquet", index=False, compression="zstd")
    entry = prices.rename(columns={"date": "entry_date", "open5m_vwap_raw": "entry_vwap_raw", "tr_price": "entry_tr_price", "buy_status": "entry_status"})
    exitp = prices.rename(columns={"date": "scheduled_exit_date", "open5m_vwap_raw": "exit_vwap_raw", "tr_price": "exit_tr_price", "sell_status": "scheduled_exit_status"})
    labels = signal[["signal_date", "code", "entry_date", "scheduled_exit_date", "label_available_at"]].merge(
        entry[["entry_date", "code", "entry_vwap_raw", "entry_tr_price", "entry_status", "touched_limit_up"]], on=["entry_date", "code"], how="left"
    ).merge(exitp[["scheduled_exit_date", "code", "exit_vwap_raw", "exit_tr_price", "scheduled_exit_status"]], on=["scheduled_exit_date", "code"], how="left")
    labels["fixed_5d_return"] = labels.exit_tr_price / labels.entry_tr_price - 1
    labels.to_parquet(Path(out_dir) / "labels.parquet", index=False, compression="zstd")
    return signal, labels


def verify_data(cfg: V2Config, out_dir: str | Path) -> dict:
    audit = json.loads((Path(out_dir) / "data_audit.json").read_text(encoding="utf-8"))
    prices = pd.read_parquet(Path(out_dir) / "execution_prices.parquet")
    labels = pd.read_parquet(Path(out_dir) / "labels.parquet")
    failures = []
    if audit["status"] != "ok": failures.append("data_audit_not_ok")
    if not PRICE_REQUIRED.issubset(prices): failures.append("execution_price_schema")
    if prices.duplicated(["date", "code"]).any(): failures.append("duplicate_execution_price_keys")
    if labels.duplicated(["signal_date", "code"]).any(): failures.append("duplicate_label_keys")
    if labels.fixed_5d_return.isna().mean() > .05: failures.append("fixed_label_missing_over_5pct")
    unknown = ~prices.limit_status.isin(["known", "inferred_candidates", "filter_disabled"]) & ~prices.no_price_limit.fillna(False)
    if unknown.any(): failures.append(f"unknown_limit_status_rows={int(unknown.sum())}")
    obj = {"status": "ok" if not failures else "blocked", "failures": failures,
           "rows": {"prices": len(prices), "labels": len(labels)},
           "coverage": {"fixed_5d_return": float(labels.fixed_5d_return.notna().mean()),
                        "complete_open5m": float(prices.data_status.isin(["complete","complete_cached"]).mean())}}
    write_json(Path(out_dir) / "verification.json", obj)
    if failures: raise ValueError(f"verification blocked: {failures}")
    return obj

"""RegimeMoE-v1: date-level regime-conditioned mixture of experts.

The script is deliberately separate from ``run_models.py``.  It consumes the
same expanding half-year contract, but keeps the market gate at date level and
publishes expert/gate diagnostics needed for model review.
"""
from __future__ import annotations

import argparse
import json
import platform
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

OOS_START = pd.Timestamp("2020-01-01")
REGIME_COLS = [
    "market_ret_5d", "market_ret_20d", "market_ret_60d",
    "market_rv_20d", "market_rv_60d", "xsec_dispersion_20d",
    "breadth_positive_20d", "market_turnover_z60",
    "factor_ic_mean_20d", "factor_ic_dispersion_20d", "factor_ic_positive_ratio_20d",
]
STYLE_COLS = [
    "book_to_price_ratio", "leverage", "liquidity", "beta", "growth",
    "residual_volatility", "non_linear_size", "earnings_yield", "momentum", "size",
]


def norm_code(s: pd.Series) -> pd.Series:
    return (s.astype(str).str.upper().str.replace(".SHSE", ".SH", regex=False)
            .str.replace(".SZSE", ".SZ", regex=False))


def load_barra(path: str, dates: pd.Series, cols: list[str]) -> pd.DataFrame:
    """Read only requested same-day Barra cross-sections from the zip archive."""
    wanted = {pd.Timestamp(x).date().isoformat() for x in pd.unique(dates)}
    pieces = []
    with zipfile.ZipFile(path) as zf:
        members = set(zf.namelist())
        for ds in sorted(wanted):
            name = f"barra/{ds}.csv"
            if name not in members:
                continue
            b = pd.read_csv(zf.open(name), usecols=["ts_code", *cols])
            b["date"] = pd.Timestamp(ds)
            b["code"] = norm_code(b["ts_code"])
            pieces.append(b[["date", "code", *cols]])
    if not pieces:
        raise ValueError(f"No requested dates found in Barra archive: {path}")
    return pd.concat(pieces, ignore_index=True)


def residualize(y: np.ndarray, industry: pd.Series, exposures: np.ndarray) -> np.ndarray:
    """OLS residual against a full set of industry dummies plus exposures."""
    ind = pd.get_dummies(industry.fillna("UNKNOWN").astype(str), drop_first=False, dtype=float)
    x = np.column_stack([ind.to_numpy(float), exposures])
    good = np.isfinite(y) & np.isfinite(x).all(axis=1)
    out = np.full(len(y), np.nan, dtype="float64")
    if good.sum() >= max(30, x.shape[1] + 5):
        xx, yy = x[good], y[good]
        out[good] = yy - xx @ (np.linalg.pinv(xx) @ yy)
    return out


def half_year_start(x: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(year=x.year, month=1 if x.month <= 6 else 7, day=1)


def half_year_series(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s)
    return pd.to_datetime(s.dt.year.astype(str) + "-" + np.where(s.dt.month <= 6, "01-01", "07-01"))


def read_panel(path: str, factor_cols: list[str], horizon: int, barra_path: str | None = None) -> pd.DataFrame:
    cols = ["date", "code", "fwd_ret_%dd" % horizon, "fwd_ret_1d", "exit_date_%dd" % horizon,
            "mcap_rank_desc", "industry", *factor_cols]
    d = pd.read_parquet(path, columns=list(dict.fromkeys(cols)))
    d["date"] = pd.to_datetime(d["date"]).dt.normalize()
    d["code"] = norm_code(d["code"])
    if "mcap_rank_desc" in d:
        d = d[pd.to_numeric(d["mcap_rank_desc"], errors="coerce") <= 3800].copy()
    d = d.sort_values(["date", "code"]).reset_index(drop=True)
    ret_col = "fwd_ret_%dd" % horizon
    d["raw_label"] = d[ret_col].groupby(d["date"]).rank(pct=True).astype("float32") * 2 - 1
    if barra_path:
        barra = load_barra(barra_path, d["date"], STYLE_COLS)
        d = d.merge(barra, on=["date", "code"], how="left", validate="many_to_one")
        chunks = []
        for _, g in d.groupby("date", sort=True):
            g = g.copy()
            g["neutral_return"] = residualize(
                pd.to_numeric(g[ret_col], errors="coerce").to_numpy(float),
                g["industry"], g[STYLE_COLS].to_numpy(float))
            chunks.append(g)
        d = pd.concat(chunks, ignore_index=True)
        d["label"] = d["neutral_return"].groupby(d["date"]).rank(pct=True).astype("float32") * 2 - 1
    else:
        d["label"] = d["raw_label"]
    d = d[d["label"].notna()].copy()
    return d


def build_regime(panel: pd.DataFrame, factor_cols: list[str], profile_path: str) -> pd.DataFrame:
    """Build features whose values at date t use only information available before t."""
    dates = pd.DatetimeIndex(sorted(panel["date"].unique()))
    prof_cols = ["date", "code", "close", "amount"]
    prof = pd.read_parquet(profile_path, columns=prof_cols)
    prof["date"] = pd.to_datetime(prof["date"]).dt.normalize()
    prof = prof.sort_values(["code", "date"])
    prof["daily_ret"] = prof.groupby("code", sort=False)["close"].pct_change()
    prof["ret20"] = prof.groupby("code", sort=False)["close"].pct_change(20)
    daily = prof.groupby("date", sort=True).agg(
        market_ret=("daily_ret", "mean"),
        xsec_dispersion=("daily_ret", "std"),
        breadth_positive=("ret20", lambda x: float((x > 0).mean())),
        turnover=("amount", "sum"),
    ).reindex(dates)
    daily["market_ret"] = daily["market_ret"].shift(1)
    daily["xsec_dispersion"] = daily["xsec_dispersion"].shift(1)
    daily["breadth_positive"] = daily["breadth_positive"].shift(1)
    daily["turnover"] = daily["turnover"].shift(1)
    daily["log_turnover"] = np.log(daily["turnover"].clip(lower=1.0))
    daily["market_turnover_z60"] = (daily["log_turnover"] - daily["log_turnover"].rolling(60, min_periods=10).mean()) / daily["log_turnover"].rolling(60, min_periods=10).std()
    daily["market_ret_5d"] = daily["market_ret"].rolling(5, min_periods=3).sum()
    daily["market_ret_20d"] = daily["market_ret"].rolling(20, min_periods=10).sum()
    daily["market_ret_60d"] = daily["market_ret"].rolling(60, min_periods=30).sum()
    daily["market_rv_20d"] = daily["market_ret"].rolling(20, min_periods=10).std()
    daily["market_rv_60d"] = daily["market_ret"].rolling(60, min_periods=30).std()
    daily["xsec_dispersion_20d"] = daily["xsec_dispersion"].rolling(20, min_periods=10).mean()
    daily["breadth_positive_20d"] = daily["breadth_positive"].rolling(20, min_periods=10).mean()

    # Compute daily factor RankIC.  It is timestamped at the first trading day
    # after the label's exit date, then shifted once more before rolling.
    ret_col = "fwd_ret_5d" if "fwd_ret_5d" in panel else [c for c in panel if c.startswith("fwd_ret_")][0]
    ic_rows = []
    for dt, g in panel.groupby("date", sort=True):
        y = pd.to_numeric(g[ret_col], errors="coerce")
        ok = y.notna()
        if ok.sum() < 20:
            continue
        yr = y[ok].rank(pct=True).to_numpy(dtype="float64")
        vals = []
        for c in factor_cols:
            x = pd.to_numeric(g.loc[ok, c], errors="coerce")
            good = x.notna().to_numpy()
            vals.append(float(np.corrcoef(x[good].rank(pct=True).to_numpy(), yr[good])[0, 1]) if good.sum() >= 20 else np.nan)
        exit_dt = pd.to_datetime(g["exit_date_5d"].dropna()).max() if "exit_date_5d" in g else dt
        ic_rows.append([dt, exit_dt, *vals])
    ic = pd.DataFrame(ic_rows, columns=["signal_date", "label_end", *factor_cols])
    if not ic.empty:
        ic["label_end"] = pd.to_datetime(ic["label_end"]).dt.normalize()
        ic["available_date"] = ic["label_end"].map(lambda x: dates[dates > x][0] if (dates > x).any() else pd.NaT)
        ic = ic.dropna(subset=["available_date"]).set_index("available_date")[factor_cols]
        ic = ic.groupby(level=0).last().reindex(dates).shift(1)
        ic20 = ic.rolling(20, min_periods=5).mean()
        daily["factor_ic_mean_20d"] = ic20.mean(axis=1)
        daily["factor_ic_dispersion_20d"] = ic20.std(axis=1)
        daily["factor_ic_positive_ratio_20d"] = (ic20 > 0).mean(axis=1)
    else:
        daily[["factor_ic_mean_20d", "factor_ic_dispersion_20d", "factor_ic_positive_ratio_20d"]] = np.nan
    out = daily[REGIME_COLS].copy().replace([np.inf, -np.inf], np.nan).fillna(0.0).reset_index().rename(columns={"index": "date"})
    return out


class Expert(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(n), nn.Linear(n, 64), nn.GELU(), nn.Dropout(.05), nn.Linear(64, 32), nn.GELU(), nn.Dropout(.05), nn.Linear(32, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


class RegimeMoE(nn.Module):
    def __init__(self, n_factor: int, n_regime: int = 11, k: int = 4):
        super().__init__()
        self.experts = nn.ModuleList([Expert(n_factor) for _ in range(k)])
        self.gate = nn.Sequential(nn.Linear(n_regime, 32), nn.GELU(), nn.Linear(32, 16), nn.GELU(), nn.Linear(16, k))
        nn.init.normal_(self.gate[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.gate[-1].bias)
    def forward(self, x, r):
        es = torch.stack([e(x) for e in self.experts], dim=1)
        g = torch.softmax(self.gate(r), dim=-1)
        return (es * g).sum(1), es, g


def corr_loss(a, b):
    a = a - a.mean(); b = b - b.mean()
    return -(a * b).mean() / (a.std(unbiased=False) * b.std(unbiased=False) + 1e-6)


def rank_features(d: pd.DataFrame, factor_cols: list[str]) -> np.ndarray:
    out = np.empty((len(d), len(factor_cols)), dtype="float32")
    for j, c in enumerate(factor_cols):
        x = pd.to_numeric(d[c], errors="coerce")
        out[:, j] = x.groupby(d["date"], sort=False).rank(pct=True).fillna(.5).to_numpy(dtype="float32") * 2 - 1
    return out


def fit_block(train: pd.DataFrame, regime: pd.DataFrame, factor_cols: list[str], seed: int = 42, max_epochs: int = 100, patience: int = 10):
    torch.manual_seed(seed); np.random.seed(seed)
    train = train.copy(); train["date"] = pd.to_datetime(train["date"])
    ds = np.array(sorted(train.date.unique()), dtype="datetime64[ns]")
    nval = max(20, int(len(ds) * .15)); fit_dates, val_dates = ds[:-nval], ds[-nval:]
    reg = regime.set_index("date")[REGIME_COLS].reindex(pd.to_datetime(ds)).astype("float32")
    reg_mu = reg.loc[pd.to_datetime(fit_dates)].mean(); reg_sd = reg.loc[pd.to_datetime(fit_dates)].std().replace(0, 1).fillna(1)
    rz = ((reg - reg_mu) / reg_sd).to_numpy(dtype="float32")
    ridx = {d: i for i, d in enumerate(ds)}
    X = rank_features(train, factor_cols); y = train["label"].to_numpy(dtype="float32")
    date_arr=train.date.to_numpy(dtype="datetime64[ns]")
    groups = [(d, np.flatnonzero(date_arr == d)) for d in ds]
    group_index={d:ix for d,ix in groups}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RegimeMoE(len(factor_cols)).to(device); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    # Keep the sampled training window on the selected device.  This preserves
    # the date-batch loss exactly while avoiding thousands of CPU->GPU copies.
    X_dev=torch.from_numpy(X.copy()).to(device); y_dev=torch.from_numpy(y.copy()).to(device); rz_dev=torch.from_numpy(rz.copy()).to(device)
    best, best_state, bad = -np.inf, None, 0
    # The specification permits 8 dates when VRAM allows it.  The RTX 4060
    # run uses this value; date-level IC/loss semantics remain unchanged.
    batch_dates = 8 if torch.cuda.is_available() else 4
    # Batch only fit dates.  Slicing the full ``groups`` list by fit-date count
    # can otherwise leak 1..batch_dates-1 validation dates into the tail batch.
    fit_groups = [(d, group_index[d]) for d in fit_dates]
    chunks = [fit_groups[i:i+batch_dates] for i in range(0, len(fit_groups), batch_dates)]
    for epoch in range(max_epochs):
        model.train(); np.random.shuffle(chunks); losses=[]; prev=None
        for chunk in chunks:
            opt.zero_grad(); all_ix=np.concatenate([ix for _,ix in chunk]); xx=X_dev[torch.from_numpy(all_ix).to(device)]; yy=y_dev[torch.from_numpy(all_ix).to(device)]; rr=rz_dev[torch.from_numpy(np.repeat([ridx[d] for d,_ in chunk], [len(ix) for _,ix in chunk])).to(device)]
            s, _, gr = model(xx, rr); scores=[]; gates=[]; pos=0
            for d, ix in chunk:
                n=len(ix); s_date=s[pos:pos+n]; yd=yy[pos:pos+n]; gd=gr[pos]
                scores.append(corr_loss(s_date, yd) + .20*nn.functional.huber_loss((s_date-s_date.mean())/(s_date.std(unbiased=False)+1e-6), yd)); gates.append(gd); pos += n
            gg=torch.stack(gates); loss=torch.stack(scores).mean() + .01*((gg.mean(0)-.25)**2).sum()
            if len(gates) > 1: loss = loss + .001*((gg[1:] - gg[:-1])**2).mean()
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); losses.append(float(loss.detach()))
        model.eval(); vals=[]; vg=[]
        with torch.no_grad():
            for d in val_dates:
                ix=group_index[d]; ix_dev=torch.from_numpy(ix).to(device); s,_,g=model(X_dev[ix_dev], rz_dev[ridx[d]]); vals.append(float(-corr_loss(s, y_dev[ix_dev]))); vg.append(g.detach().cpu().numpy())
        metric=float(np.mean(vals)) if vals else -np.inf
        if metric > best + 1e-5: best=metric; best_state={k:v.detach().clone() for k,v in model.state_dict().items()}; bad=0
        else: bad += 1
        if bad >= patience: break
    if best_state: model.load_state_dict(best_state)
    return model, {"epochs": epoch+1, "best_val_mean_daily_ic": best, "train_dates": len(fit_dates), "validation_dates": len(val_dates), "regime_mean": reg_mu.to_dict(), "regime_std": reg_sd.to_dict(), "final_loss": float(np.mean(losses)), "device": str(device)}


def predict(model, d: pd.DataFrame, regime: pd.DataFrame, factor_cols: list[str], scaler: dict):
    x = rank_features(d, factor_cols); r = regime.set_index("date")[REGIME_COLS].reindex(d.date).astype("float32")
    mu=pd.Series(scaler["regime_mean"]); sd=pd.Series(scaler["regime_std"]); r=((r-mu)/sd).fillna(0).to_numpy(dtype="float32")
    device=next(model.parameters()).device
    with torch.no_grad():
        s, e, g = model(torch.from_numpy(x.copy()).to(device), torch.from_numpy(r.copy()).to(device)); return s.cpu().numpy(), e.cpu().numpy(), g.cpu().numpy()


def run(panel_path: str, factor_cols: list[str], profile_path: str, out_dir: str, horizon: int = 5, max_train_rows: int = 1_000_000, end_date: str | None = None, max_epochs: int = 100, patience: int = 10, barra_path: str | None = None):
    out=Path(out_dir); out.mkdir(parents=True, exist_ok=True); t0=time.time()
    panel=read_panel(panel_path, factor_cols, horizon, barra_path)
    if end_date: panel=panel[panel.date <= pd.Timestamp(end_date)].copy()
    cache=out/"regime_features.parquet"
    regime=pd.read_parquet(cache) if cache.exists() else build_regime(panel, factor_cols, profile_path)
    if not cache.exists(): regime.to_parquet(cache,index=False)
    panel=panel.merge(regime, on="date", how="left", validate="many_to_one")
    panel["walkforward_block"] = half_year_series(panel["date"])
    blocks=sorted(panel.loc[panel.date >= OOS_START,"walkforward_block"].unique()); rows=[]; diags=[]
    for block in blocks:
        train=panel[panel.date < block].copy(); test=panel[panel.walkforward_block == block].copy()
        if train.empty or test.empty: continue
        if max_train_rows and len(train)>max_train_rows:
            dates_train=sorted(train.date.unique()); per=max(1,max_train_rows//len(dates_train)); train=pd.concat([g.sample(min(len(g),per),random_state=42) for _,g in train.groupby("date",sort=False)])
        model, diag=fit_block(train, regime, factor_cols, max_epochs=max_epochs, patience=patience)
        # Scaler is fit inside fit_block; replay the same fit to avoid any OOS normalization.
        scaler={"regime_mean":diag["regime_mean"],"regime_std":diag["regime_std"]}
        s,e,g=predict(model,test,regime,factor_cols,scaler)
        z=pd.DataFrame({"date":test.date.to_numpy(),"code":test.code.to_numpy(),"model_id":"RegimeMoE-v1","final_score":s,"expert1_score":e[:,0],"expert2_score":e[:,1],"expert3_score":e[:,2],"expert4_score":e[:,3],"gate1":g[:,0],"gate2":g[:,1],"gate3":g[:,2],"gate4":g[:,3],"walkforward_block":str(pd.Timestamp(block).date()),"sample_type":"oos"})
        rows.append(z); diag.update({"block":str(block.date()),"test_rows":len(test),"fit_seconds":round(time.time()-t0,2)}); diags.append(diag)
    scores=pd.concat(rows,ignore_index=True); scores.to_parquet(out/"regime_moe_scores_oos.parquet",index=False)
    scored=scores.merge(panel[["date","code",f"fwd_ret_{horizon}d","label","raw_label"]],on=["date","code"],how="left")
    daily=[]
    for dt,g in scored.groupby("date",sort=True):
        y=g["label"].to_numpy(); rec={"date":dt}
        for c in ["expert1_score","expert2_score","expert3_score","expert4_score","final_score"]: rec[c+"_ic"]=float(np.corrcoef(g[c].rank(pct=True),pd.Series(y).rank(pct=True))[0,1])
        rec["final_score_raw_return_ic"] = float(np.corrcoef(g["final_score"].rank(pct=True), g["raw_label"].rank(pct=True))[0,1])
        for c in ["gate1","gate2","gate3","gate4"]: rec[c]=float(g[c].iloc[0])
        rec["dominant_expert"] = int(np.argmax([rec[f"gate{i}"] for i in range(1,5)])+1); daily.append(rec)
    daily=pd.DataFrame(daily).merge(regime,on="date",how="left"); daily.to_csv(out/"regime_moe_daily_diagnostics.csv",index=False,encoding="utf-8-sig")
    gate_cols=[f"gate{i}" for i in range(1,5)]; dist=[]
    for c in gate_cols:
        x=daily[c]; dist.append({"expert":c.replace("gate", "Expert "),"mean":x.mean(),"median":x.median(),"std":x.std(),"p10":x.quantile(.1),"p90":x.quantile(.9),"dominant_ratio":float((daily.dominant_expert==int(c[-1])).mean())})
    corr=daily[gate_cols+REGIME_COLS].corr().loc[gate_cols,REGIME_COLS].reset_index().rename(columns={"index":"gate"})
    corr.to_csv(out/"regime_moe_gate_regime_corr.csv",index=False,encoding="utf-8-sig"); pd.DataFrame(dist).to_csv(out/"regime_moe_gate_distribution.csv",index=False,encoding="utf-8-sig")
    expert_cols=[f"expert{i}_score" for i in range(1,5)]
    sample_scores=scores[expert_cols].sample(min(len(scores), 250000), random_state=42)
    expert_corr=sample_scores.corr().to_numpy(dtype="float64")
    off_diag=expert_corr[np.triu_indices_from(expert_corr, k=1)]
    status={"gate_collapse":bool((daily[gate_cols].max(axis=1)>0.8).mean()>0.8),"expert_collapse":bool(np.nanmean(off_diag)>0.95),"mean_expert_pair_corr":float(np.nanmean(off_diag))}
    (out/"regime_moe_training_diagnostics.json").write_text(json.dumps({"blocks":diags,"collapse_checks":status,"runtime_seconds":round(time.time()-t0,2)},ensure_ascii=False,indent=2),encoding="utf-8")
    pd.DataFrame([{"model_id":"RegimeMoE-v1","horizon":horizon,"oos_start":"2020-01-01","eval_dates":len(daily),"mean_rank_ic":daily.final_score_ic.mean(),"rank_ir":daily.final_score_ic.mean()/daily.final_score_ic.std(),"ic_win_rate":(daily.final_score_ic>0).mean(),"status":"ok"}]).to_csv(out/"regime_moe_metrics.csv",index=False,encoding="utf-8-sig")
    manifest={"model_id":"RegimeMoE-v1","factor_count":len(factor_cols),"factor_cols":factor_cols,"regime_cols":REGIME_COLS,"num_experts":4,"expert_architecture":"LayerNorm(39)->64 GELU Dropout(.05)->32 GELU Dropout(.05)->1","gate_architecture":"11->32 GELU->16 GELU->4 Softmax(tau=1.0)","loss":"IC + 0.20 Huber + 0.01 balance + 0.001 smooth","optimizer":"AdamW(lr=0.001,weight_decay=0.0001)","walkforward":"expanding_refit_each_Jan_and_Jul","universe":"ma3800","execution":"next_trade_day_open5m_vwap","oos_start":"2020-01-01","profile_source":profile_path,"target":"daily cross-sectional rank of return residualized on industry dummies and all 10 Barra styles" if barra_path else "daily cross-sectional raw return rank","barra_source":barra_path,"barra_styles":STYLE_COLS if barra_path else [],"collapse_checks":status,"platform":platform.platform()}
    (out/"regime_moe_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--panel",required=True); ap.add_argument("--factor-cols",required=True); ap.add_argument("--profile",default="_factor_demo_tmp/stock_profile_ma3800.parquet"); ap.add_argument("--out-dir",default="backtest_framework/model_results/regime_moe_v1"); ap.add_argument("--horizon",type=int,default=5); ap.add_argument("--max-train-rows",type=int,default=1000000); ap.add_argument("--max-epochs",type=int,default=100); ap.add_argument("--patience",type=int,default=10); ap.add_argument("--end-date",default=None); ap.add_argument("--barra",default=None); a=ap.parse_args(); run(a.panel,[x.strip() for x in a.factor_cols.split(",") if x.strip()],a.profile,a.out_dir,a.horizon,a.max_train_rows,a.end_date,a.max_epochs,a.patience,a.barra)

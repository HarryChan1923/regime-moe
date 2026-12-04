from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .config import V2Config
from .evaluation import neutralize_scores
from .io import write_json


def rank_features(signal: pd.DataFrame, factor_cols: tuple[str, ...], missing_flags: bool = False) -> tuple[np.ndarray, list[str]]:
    """Transform the complete signal cross-section, independently of future labels."""
    values, names = [], []
    for c in factor_cols:
        x = pd.to_numeric(signal[c], errors="coerce")
        r = x.groupby(signal.signal_date, sort=False).rank(pct=True, method="average") * 2 - 1
        values.append(r.fillna(0).to_numpy("float32")); names.append(c)
        if missing_flags:
            values.append(x.isna().to_numpy("float32")); names.append(f"{c}__missing")
    return np.column_stack(values), names


def walkforward_split(frame: pd.DataFrame, block_start: pd.Timestamp, validation_days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cutoff = pd.Timestamp(block_start) - pd.Timedelta(nanoseconds=1)
    available = frame.label_available_at.notna() & frame.label_available_at.le(cutoff) & frame.fixed_5d_return.notna()
    history = frame.loc[available & frame.signal_date.lt(block_start)]
    dates = pd.DatetimeIndex(sorted(history.signal_date.unique()))
    if len(dates) <= validation_days:
        raise ValueError(f"not enough realized history for fixed {validation_days}-day validation")
    val_dates = dates[-validation_days:]; val_start = val_dates[0]
    fit = history.label_available_at.lt(val_start) & history.signal_date.lt(val_start)
    fit_idx = history.index[fit].to_numpy(); val_idx = history.index[history.signal_date.isin(val_dates)].to_numpy()
    test_idx = frame.index[(frame.signal_date >= block_start) & (frame.signal_date < block_start + pd.offsets.MonthBegin(6))].to_numpy()
    fit_dates = set(frame.loc[fit_idx, "signal_date"]); vd = set(frame.loc[val_idx, "signal_date"])
    if fit_dates & vd: raise AssertionError("training and validation dates overlap")
    if len(fit_idx) == 0 or len(val_idx) == 0: raise ValueError("empty fit or validation split")
    return fit_idx, val_idx, test_idx


def date_batches(frame: pd.DataFrame, indices: np.ndarray, batch_dates: int) -> list[tuple[np.ndarray, list[int]]]:
    groups = [g.index.to_numpy() for _, g in frame.loc[indices].groupby("signal_date", sort=True)]
    return [(np.concatenate(groups[i:i + batch_dates]),[len(x) for x in groups[i:i + batch_dates]]) for i in range(0, len(groups), batch_dates)]


_IC_DESIGN_CACHE: dict[tuple[pd.Timestamp, tuple[str, ...]], np.ndarray] = {}


def _daily_ic(frame: pd.DataFrame, pred: np.ndarray) -> float:
    """Daily neutralized RankIC with cached OLS column spaces.

    The cached Q matrix spans exactly the intercept, log-cap and industry dummy
    regressors used by ``neutralize_scores``.  Only the score vector changes at
    each epoch, so residualizing it with Q(Q' y) is algebraically identical to
    refitting OLS while avoiding thousands of repeated design decompositions.
    """
    vals: list[float] = []
    work = frame[["signal_date", "code", "industry", "float_market_cap", "fixed_5d_return"]].copy()
    work["_pred"] = np.asarray(pred, dtype="float64")
    for date, g in work.groupby("signal_date", sort=False):
        cap = pd.to_numeric(g.float_market_cap, errors="coerce")
        valid = cap.gt(0) & g._pred.notna() & g.fixed_5d_return.notna()
        if valid.sum() < 3:
            continue
        h = g.loc[valid]
        key = (pd.Timestamp(date), tuple(h.code.astype(str)))
        q = _IC_DESIGN_CACHE.get(key)
        if q is None:
            ind = h.industry.fillna("Unknown").astype(str)
            dummies = pd.get_dummies(ind, drop_first=True, dtype=float)
            design = np.column_stack([
                np.ones(len(h)), np.log(pd.to_numeric(h.float_market_cap, errors="coerce").to_numpy("float64")),
                dummies.to_numpy("float64"),
            ])
            q, _ = np.linalg.qr(design, mode="reduced")
            _IC_DESIGN_CACHE[key] = q
        # Match neutralize_scores: winsorize the raw signal before OLS.
        raw = h._pred.to_numpy("float64")
        score = np.clip(raw, np.quantile(raw, .01), np.quantile(raw, .99))
        residual = score - q @ (q.T @ score)
        vals.append(pd.Series(residual).corr(h.fixed_5d_return.reset_index(drop=True), method="spearman"))
    return float(np.nanmean(vals)) if vals else -np.inf


def _daily_factor_ic(frame: pd.DataFrame, X: np.ndarray, factor_cols: tuple[str, ...]) -> pd.DataFrame:
    rows=[]
    for date,g in frame.groupby("signal_date",sort=True):
        ix=g.index.to_numpy();xx=np.asarray(X[ix,:len(factor_cols)],dtype="float64")
        yy=g.label_rank.to_numpy("float64");mask=g[list(factor_cols)].notna().to_numpy("float64")*np.isfinite(yy)[:,None]
        n=mask.sum(0);sx=(xx*mask).sum(0);sy=(yy[:,None]*mask).sum(0)
        sxx=(xx*xx*mask).sum(0);syy=(yy[:,None]**2*mask).sum(0);sxy=(xx*yy[:,None]*mask).sum(0)
        cov=sxy-sx*sy/np.maximum(n,1);vx=sxx-sx*sx/np.maximum(n,1);vy=syy-sy*sy/np.maximum(n,1)
        corr=np.where((n>=20)&(vx>0)&(vy>0),cov/np.sqrt(vx*vy),np.nan)
        rows.append([date,*corr])
    return pd.DataFrame(rows,columns=["signal_date",*factor_cols])


def _direction_signs(daily_ic: pd.DataFrame, fit_dates: pd.Series, factor_cols: tuple[str, ...]) -> np.ndarray:
    mean=daily_ic[daily_ic.signal_date.isin(pd.to_datetime(fit_dates).unique())][list(factor_cols)].mean()
    return np.where(mean.fillna(0).to_numpy()>=0,1.,-1.).astype("float32")


class TorchRegressor:
    def __init__(self, n_input: int, experts: int, dynamic_gate: bool, seed: int, lr: float = 1e-3,
                 weight_decay: float = 1e-4, dropout: float = .05):
        import torch
        from torch import nn
        torch.manual_seed(seed); np.random.seed(seed)
        class Expert(nn.Module):
            def __init__(self):
                super().__init__(); self.net = nn.Sequential(nn.LayerNorm(n_input), nn.Linear(n_input,64),nn.GELU(),nn.Dropout(dropout),nn.Linear(64,32),nn.GELU(),nn.Dropout(dropout),nn.Linear(32,1))
            def forward(self,x): return self.net(x).squeeze(-1)
        class Net(nn.Module):
            def __init__(self):
                super().__init__(); self.experts=nn.ModuleList([Expert() for _ in range(experts)])
                self.gate = nn.Sequential(nn.Linear(11,32),nn.GELU(),nn.Linear(32,16),nn.GELU(),nn.Linear(16,experts)) if dynamic_gate else None
                self.logits = nn.Parameter(torch.zeros(experts)) if experts > 1 and not dynamic_gate else None
            def forward(self,x,r):
                es=torch.stack([e(x) for e in self.experts],1)
                if self.gate is not None: g=torch.softmax(self.gate(r),-1)
                elif self.logits is not None: g=torch.softmax(self.logits,0).expand(len(x),-1)
                else: g=torch.ones((len(x),1),device=x.device)
                return (es*g).sum(1),es,g
        self.torch=torch; self.nn=nn; self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net=Net().to(self.device); self.opt=torch.optim.AdamW(self.net.parameters(),lr=lr,weight_decay=weight_decay)

    def bind_data(self, X, R, y):
        torch=self.torch
        self.Xdev=torch.from_numpy(np.asarray(X)).to(self.device)
        self.Rdev=torch.from_numpy(np.asarray(R)).to(self.device)
        self.Ydev=torch.from_numpy(np.asarray(y,dtype="float32").copy()).to(self.device)

    def fit_epoch(self, frame, batches):
        torch=self.torch; self.net.train(); losses=[]
        for ix,lengths in batches:
            ixdev=torch.from_numpy(ix).to(self.device);xx=self.Xdev[ixdev];rr=self.Rdev[ixdev];yy=self.Ydev[ixdev]
            self.opt.zero_grad(); pred,_,g=self.net(xx,rr)
            k=len(lengths);gid=torch.repeat_interleave(torch.arange(k,device=self.device),torch.tensor(lengths,device=self.device))
            count=torch.tensor(lengths,device=self.device,dtype=pred.dtype)
            def grouped(v):
                out=torch.zeros(k,device=self.device,dtype=pred.dtype);return out.index_add(0,gid,v)
            sa=grouped(pred);sb=grouped(yy);saa=grouped(pred*pred);sbb=grouped(yy*yy);sab=grouped(pred*yy)
            ma=sa/count;mb=sb/count;cov=sab/count-ma*mb
            va=(saa/count-ma*ma).clamp_min(0);vb=(sbb/count-mb*mb).clamp_min(0)
            corr=-cov/(torch.sqrt(va*vb)+1e-6)
            az=(pred-ma[gid])/(torch.sqrt(va)[gid]+1e-6)
            huber=grouped(self.nn.functional.huber_loss(az,yy,reduction="none"))/count
            loss=(corr+.2*huber).mean()
            if g.shape[1]>1: loss=loss+.01*((g.mean(0)-1/g.shape[1])**2).sum()
            loss.backward(); torch.nn.utils.clip_grad_norm_(self.net.parameters(),5); self.opt.step(); losses.append(float(loss.detach()))
        return float(np.mean(losses))

    def predict_indices(self,indices,batch=100000):
        out=[]; self.net.eval(); torch=self.torch
        with torch.no_grad():
            for i in range(0,len(indices),batch):
                ix=torch.from_numpy(indices[i:i+batch].copy()).to(self.device);p,_,_=self.net(self.Xdev[ix],self.Rdev[ix]);out.append(p.cpu().numpy())
        return np.concatenate(out)


def _regime_features(frame: pd.DataFrame, prices: pd.DataFrame, factor_cols: tuple[str, ...]) -> np.ndarray:
    """The v1 eleven states, rebuilt with point-in-time label availability."""
    dates=pd.DatetimeIndex(sorted(frame.signal_date.unique()))
    px=prices[["date","code","tr_price","daily_amount"]].copy().sort_values(["code","date"])
    px["ret1"]=px.groupby("code",sort=False).tr_price.pct_change(fill_method=None)
    px["ret20"]=px.groupby("code",sort=False).tr_price.pct_change(20,fill_method=None)
    daily=px.groupby("date").agg(market_ret=("ret1","mean"),xsec_dispersion=("ret1","std"),
                                  breadth_positive=("ret20",lambda x:float((x>0).mean())),turnover=("daily_amount","sum")).reindex(dates)
    # Initial v2 isolation contract: gate sees state through the prior close.
    daily[["market_ret","xsec_dispersion","breadth_positive","turnover"]]=daily[["market_ret","xsec_dispersion","breadth_positive","turnover"]].shift(1)
    daily["market_ret_5d"]=daily.market_ret.rolling(5,min_periods=3).sum()
    daily["market_ret_20d"]=daily.market_ret.rolling(20,min_periods=10).sum()
    daily["market_ret_60d"]=daily.market_ret.rolling(60,min_periods=30).sum()
    daily["market_rv_20d"]=daily.market_ret.rolling(20,min_periods=10).std()
    daily["market_rv_60d"]=daily.market_ret.rolling(60,min_periods=30).std()
    daily["xsec_dispersion_20d"]=daily.xsec_dispersion.rolling(20,min_periods=10).mean()
    daily["breadth_positive_20d"]=daily.breadth_positive.rolling(20,min_periods=10).mean()
    logt=np.log(daily.turnover.clip(lower=1));daily["market_turnover_z60"]=(logt-logt.rolling(60,min_periods=10).mean())/logt.rolling(60,min_periods=10).std()
    ic_rows=[]
    for dt,g in frame.groupby("signal_date",sort=True):
        valid=g.fixed_5d_return.notna(); vals=[]
        for c in factor_cols:
            ok=valid & pd.to_numeric(g[c],errors="coerce").notna()
            vals.append(g.loc[ok,c].corr(g.loc[ok,"fixed_5d_return"],method="spearman") if ok.sum()>=20 else np.nan)
        available=g.label_available_at.dropna().max()
        if pd.notna(available): ic_rows.append([available,*vals])
    ic=pd.DataFrame(ic_rows,columns=["available_date",*factor_cols]).groupby("available_date").last().reindex(dates)
    ic20=ic.rolling(20,min_periods=5).mean().shift(1)
    daily["factor_ic_mean_20d"]=ic20.mean(axis=1)
    daily["factor_ic_dispersion_20d"]=ic20.std(axis=1)
    daily["factor_ic_positive_ratio_20d"]=(ic20.gt(0).sum(axis=1)/ic20.notna().sum(axis=1).replace(0,np.nan))
    cols=["market_ret_5d","market_ret_20d","market_ret_60d","market_rv_20d","market_rv_60d","xsec_dispersion_20d",
          "breadth_positive_20d","market_turnover_z60","factor_ic_mean_20d","factor_ic_dispersion_20d","factor_ic_positive_ratio_20d"]
    return daily[cols].replace([np.inf,-np.inf],np.nan).fillna(0).reindex(frame.signal_date).to_numpy("float32", copy=True)


def train_baselines(cfg: V2Config, out_dir: str | Path) -> None:
    root=Path(out_dir); signal=pd.read_parquet(root/"signal_panel.parquet"); labels=pd.read_parquet(root/"labels.parquet")
    frame=signal.merge(labels[["signal_date","code","fixed_5d_return"]],on=["signal_date","code"],how="left",validate="one_to_one")
    frame["label_rank"]=frame.fixed_5d_return.groupby(frame.signal_date).rank(pct=True).astype("float32")*2-1
    prices=pd.read_parquet(root/"execution_prices.parquet")
    xcache=root/"feature_matrix.npy";rcache=root/"regime_matrix.npy"
    if xcache.exists(): X=np.load(xcache,mmap_mode="c");names=list(cfg.factor_cols)
    else:
        X,names=rank_features(frame,cfg.factor_cols);np.save(xcache,X)
    if rcache.exists(): R=np.load(rcache,mmap_mode="c")
    else:
        R=_regime_features(frame,prices,cfg.factor_cols);np.save(rcache,R)
    iccache=root/"daily_factor_ic.parquet"
    if iccache.exists(): daily_factor_ic=pd.read_parquet(iccache)
    else:
        daily_factor_ic=_daily_factor_ic(frame,X,cfg.factor_cols);daily_factor_ic.to_parquet(iccache,index=False)
    blocks=pd.date_range(pd.Timestamp(cfg.oos_start),pd.Timestamp(cfg.oos_end or frame.signal_date.max()),freq="6MS")
    score_rows=[]; run_id=cfg.config_hash()[:16];ckpt=root/"baseline_blocks";ckpt.mkdir(exist_ok=True)
    partial_path=root/"training_diagnostics.partial.json"
    if partial_path.exists():
        import json
        diagnostics=json.loads(partial_path.read_text(encoding="utf-8")).get("blocks",[])
    else: diagnostics=[]
    diag_keys={(x["block"],x["model_id"],int(x["seed"])) for x in diagnostics}
    models={"B5_dynamic_gate":(4,True)}
    for block in blocks:
        fit_idx,val_idx,test_idx=walkforward_split(frame,block,cfg.validation_days)
        if len(test_idx)==0: continue
        for seed in (cfg.seeds[0],):
            for model_id,spec in models.items():
                part=ckpt/f"{block:%Y%m%d}_{model_id}_seed{seed}.parquet"
                if part.exists():
                    score_rows.append(pd.read_parquet(part));continue
                t0=time.time(); history_idx=np.concatenate([fit_idx,val_idx]);curve=None
                if model_id=="B0_factor_equal":
                    signs=_direction_signs(daily_factor_ic,frame.loc[fit_idx,"signal_date"],cfg.factor_cols);q=(X[val_idx,:len(signs)]*signs).mean(1)
                    pred_test=(X[test_idx,:len(signs)]*signs).mean(1);best_epoch=0;val_ic=_daily_ic(frame.loc[val_idx],q)
                elif model_id=="B1_ridge":
                    best=None
                    for alpha in (1.,10.,100.):
                        m=Ridge(alpha=alpha).fit(X[fit_idx],frame.loc[fit_idx,"label_rank"]); q=m.predict(X[val_idx]); metric=_daily_ic(frame.loc[val_idx],q)
                        if best is None or metric>best[0]: best=(metric,alpha)
                    m=Ridge(alpha=best[1]).fit(X[history_idx],frame.loc[history_idx,"label_rank"]);pred_test=m.predict(X[test_idx]);best_epoch=0;val_ic=best[0]
                else:
                    experts,dynamic=spec; dynamic = dynamic if model_id=="B5_dynamic_gate" else False
                    # B3 uses equal inference; B4 learns constant logits. Both use independent experts.
                    net=TorchRegressor(X.shape[1],experts,dynamic,seed)
                    net.bind_data(X,R,frame.label_rank.to_numpy("float32"))
                    if model_id=="B3_four_mlp_equal": net.net.logits.requires_grad_(False)
                    batches=date_batches(frame,fit_idx,cfg.date_batch_size); best=(-np.inf,None,0); bad=0; curve=[]
                    for epoch in range(1,cfg.max_epochs+1):
                        loss=net.fit_epoch(frame,batches); q=net.predict_indices(val_idx); metric=_daily_ic(frame.loc[val_idx],q);curve.append({"epoch":epoch,"loss":loss,"val_ic":metric})
                        if metric>best[0]+1e-5: best=(metric,copy.deepcopy(net.net.state_dict()),epoch);bad=0
                        else: bad+=1
                        if bad>=cfg.patience: break
                    best_epoch=best[2];val_ic=best[0]
                    # Required full-history refit from scratch for selected epoch.
                    del net
                    net=TorchRegressor(X.shape[1],experts,dynamic,seed)
                    net.bind_data(X,R,frame.label_rank.to_numpy("float32"))
                    if model_id=="B3_four_mlp_equal": net.net.logits.requires_grad_(False)
                    full_batches=date_batches(frame,history_idx,cfg.date_batch_size)
                    for _ in range(best_epoch): net.fit_epoch(frame,full_batches)
                    pred_test=net.predict_indices(test_idx)
                test=frame.loc[test_idx,["signal_date","code","industry","float_market_cap"]].copy().rename(columns={"signal_date":"date"})
                test["score_raw"]=pred_test;test["score_neutral"]=neutralize_scores(test)
                test["run_id"]=run_id;test["model_id"]=model_id;test["seed"]=seed;test["walkforward_block"]=block
                result=test[["run_id","model_id","seed","walkforward_block","date","code","score_raw","score_neutral"]]
                result.to_parquet(part,index=False,compression="zstd");score_rows.append(result)
                rec={"block":str(block.date()),"model_id":model_id,"seed":seed,"fit_rows":len(fit_idx),"validation_rows":len(val_idx),"test_rows":len(test_idx),"best_epoch":best_epoch,"validation_ic":val_ic,"seconds":time.time()-t0,"learning_curve":curve}
                key=(rec["block"],rec["model_id"],int(rec["seed"]))
                if key not in diag_keys: diagnostics.append(rec);diag_keys.add(key)
                write_json(partial_path,{"run_id":run_id,"blocks":diagnostics})
    pd.concat(score_rows,ignore_index=True).to_parquet(root/"scores_oos.parquet",index=False,compression="zstd")
    write_json(root/"training_diagnostics.json",{"run_id":run_id,"feature_names":names,"blocks":diagnostics,"contract":{"validation_days":cfg.validation_days,"label_available_filter":True,"refit_all_realized_history":True}})

from __future__ import annotations

import numpy as np
import pandas as pd

from model_research.regime_moe_v2.evaluation import neutralize_scores, simulate_five_sleeves
from model_research.regime_moe_v2.modeling import date_batches, rank_features, walkforward_split
from model_research.regime_moe_v2.data import _round_tick


def test_future_label_does_not_change_signal_transform():
    d=pd.DataFrame({"signal_date":np.repeat(pd.bdate_range("2020-01-01",periods=2),3),"f":[1.,2.,np.nan,3.,4.,5.]})
    x,_=rank_features(d,("f",)); changed=d.copy();changed["future_return"]=[99]*len(d)
    y,_=rank_features(changed,("f",));np.testing.assert_array_equal(x,y)


def test_split_purges_unrealized_labels_and_batches_do_not_leak():
    dates=pd.bdate_range("2019-01-01",periods=260);d=pd.DataFrame({"signal_date":dates,"label_available_at":dates+pd.offsets.BDay(6),"fixed_5d_return":1.})
    fit,val,_=walkforward_split(d,pd.Timestamp("2020-01-01"),120)
    assert d.loc[fit,"label_available_at"].max()<d.loc[val,"signal_date"].min()
    assert set(np.concatenate([x for x,_ in date_batches(d,fit,8)]))==set(fit)
    assert not set(fit)&set(val)


def test_neutralization_is_explicit_and_finite():
    n=60;d=pd.DataFrame({"date":pd.Timestamp("2020-01-01"),"score_raw":np.arange(n),"industry":np.where(np.arange(n)%2,"A","B"),"float_market_cap":np.exp(np.linspace(10,12,n))})
    r=neutralize_scores(d);assert r.notna().all();assert abs(np.corrcoef(r,np.log(d.float_market_cap))[0,1])<1e-10


def _prices():
    dates=pd.bdate_range("2020-01-01",periods=12);rows=[]
    for d in dates:
        for code,price in [("A",10.),("B",10.)]:
            rows.append({"date":d,"code":code,"tr_price":price,"buy_status":"filled","sell_status":"filled"})
    x=pd.DataFrame(rows);x.loc[(x.date==dates[2])&(x.code=="B"),"buy_status"]="blocked_limit_up"
    x.loc[(x.date==dates[6])&(x.code=="A"),"sell_status"]="blocked_limit_down"
    return x


def test_blocked_entry_keeps_cash_and_delayed_exit_is_recorded():
    dates=pd.bdate_range("2020-01-01",periods=12)
    scores=[2.,1.,1.,2.,2.,1.,2.,1.,2.,1.,1.,2.]
    s=pd.DataFrame({"signal_date":np.repeat(dates[:6],2),"code":["A","B"]*6,"score_neutral":scores})
    d,t,p,c=simulate_five_sleeves(s,_prices(),0.,"m",42,.5)
    blocked=t[(t.side=="buy")&(t.status=="blocked_limit_up")];assert len(blocked)==1
    assert d.loc[d.date==dates[2],"cash"].iloc[0]>0
    delayed=c[c.code.eq("A") & c.scheduled_exit_date.eq(dates[6])]
    assert len(delayed)==1 and delayed.actual_exit_date.iloc[0]==dates[7]
    assert np.allclose(d.nav,1.0)


def test_no_rolling_return_approximation_in_v2_source():
    from pathlib import Path
    text="\n".join(p.read_text(encoding="utf-8") for p in Path("model_research/regime_moe_v2").glob("*.py"))
    assert "rolling(5).mean()/5" not in text


def test_price_tick_uses_half_up_not_bankers_rounding():
    got=_round_tick(pd.Series([10.005,10.0049,10.015])).tolist()
    assert got==[10.01,10.0,10.02]

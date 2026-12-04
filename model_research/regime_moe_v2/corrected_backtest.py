"""Price-driven, cash-constrained ledger; profits are never reinvested."""
import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd



def simulate(scores, prices, pct=.05, bps=0):
    dates = pd.DatetimeIndex(sorted(prices.date.unique()))
    codes = np.array(sorted(prices.code.unique()))
    lookup = {c:i for i,c in enumerate(codes)}
    px = prices.pivot(index='date', columns='code', values='tr_price').reindex(index=dates, columns=codes).to_numpy(float)
    ok = prices.assign(ok=prices.buy_status.eq('filled')).pivot(index='date', columns='code', values='ok').reindex(index=dates, columns=codes).fillna(False).to_numpy(bool, copy=True)
    ok &= np.isfinite(px) & (px > 0)
    targets = {}
    for date,g in scores.groupby('date', sort=True):
        g=g.loc[g.score_neutral.notna()].sort_values(['score_neutral','code'],ascending=[False,True])
        targets[pd.Timestamp(date)] = np.array([lookup[c] for c in g.head(max(1,int(np.ceil(len(g)*pct)))).code],dtype=int)
    q=np.zeros((5,len(codes))); due=np.full(q.shape, 10**9,dtype=int)
    cash=np.full(5,.2); reserve=np.zeros(5); mark=np.zeros(len(codes))
    daily=[]; trades=[]; positions=[]; fee_rate=bps/10000
    first=dates.searchsorted(scores.date.min())+1
    for di,date in enumerate(dates):
        valid=ok[di]; mark[valid]=px[di,valid]
        if di < first: continue
        sid=(di-first)%5; chosen=targets.get(dates[di-1]); start=len(trades)
        for s in range(5):
            matured=(q[s]>0)&(due[s]<=di)
            keep=np.zeros(len(codes),bool)
            if s==sid and chosen is not None: keep[chosen]=True
            sell=matured & valid & ~keep
            for j in np.flatnonzero(sell):
                value=q[s,j]*mark[j]; fee=value*fee_rate
                cash[s]+=value-fee; trades.append((date,s,codes[j],-q[s,j],value,fee,'filled'))
            q[s,sell]=0; due[s,sell]=10**9
        if chosen is not None:
            # Withdraw realized profits into a non-invested reserve. Losses
            # are not topped up from other sleeves or from external capital.
            equity=cash[sid]+q[sid]@mark
            withdraw=min(cash[sid],max(0.,equity-.2))
            cash[sid]-=withdraw; reserve[sid]+=withdraw
            locked=(q[sid]>0)&~valid
            budget=max(0.,min(.2,cash[sid]+q[sid]@mark)-q[sid,locked]@mark[locked])
            desired=np.zeros(len(codes)); desired[chosen]=budget/len(chosen)
            current=q[sid]*mark
            reduce=(q[sid]>0)&valid&(current>desired)
            for j in np.flatnonzero(reduce):
                value=current[j]-desired[j]; qty=value/mark[j];fee=value*fee_rate
                q[sid,j]-=qty;cash[sid]+=value-fee
                trades.append((date,sid,codes[j],-qty,value,fee,'filled'))
            wants=np.maximum(0,desired-q[sid]*mark); wants[~valid]=0
            scale=min(1.,max(0.,cash[sid])/(wants.sum()*(1+fee_rate))) if wants.sum() else 0.
            for j in chosen:
                if not valid[j]:
                    trades.append((date,sid,codes[j],0.,0.,0.,'no_price_or_no_trade'));continue
                value=wants[j]*scale;qty=value/mark[j];fee=value*fee_rate
                if value>1e-15:
                    q[sid,j]+=qty;cash[sid]-=value+fee
                    trades.append((date,sid,codes[j],qty,value,fee,'filled'))
                if q[sid,j]>0: due[sid,j]=di+5
        assert cash.min()>-1e-10
        mv=float((q*mark).sum()); eq=float(cash.sum()+reserve.sum()+mv)
        today=trades[start:]
        daily.append((date,eq,float(cash.sum()),float(reserve.sum()),mv,sum(t[5] for t in today),sum(t[4] for t in today),int(((q>0)&~valid).sum())))
        for s,j in zip(*np.nonzero(q>1e-15)):
            positions.append((date,s,codes[j],q[s,j],mark[j],q[s,j]*mark[j],bool(not valid[j]),bool(due[s,j]<=di)))
    d=pd.DataFrame(daily,columns=['date','equity','cash','profit_reserve','market_value','fees','traded_notional','stale_positions'])
    d['pnl']=d.equity.diff();d.loc[0,'pnl']=d.equity.iloc[0]-1
    d['cumulative_return']=d.pnl.cumsum()
    assert np.allclose(1+d.cumulative_return,d.equity)
    return d,pd.DataFrame(trades,columns=['date','sleeve','code','quantity','notional','fee','status']),pd.DataFrame(positions,columns=['date','sleeve','code','quantity','mark','market_value','stale','overdue'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    root = parser.parse_args().run_dir
    out=root/'corrected_simple';out.mkdir(exist_ok=True)
    scores=pd.read_parquet(root/'scores_oos.parquet'); prices=pd.read_parquet(root/'execution_prices.parquet',columns=['date','code','tr_price','buy_status'])
    metrics=[]
    for pct in [.05,.10,.20]:
        d,t,p=simulate(scores,prices,pct)
        stem=f'top{round(pct*100)}'
        d.to_parquet(out/f'{stem}_daily.parquet',index=False);t.to_parquet(out/f'{stem}_trades.parquet',index=False);p.to_parquet(out/f'{stem}_positions.parquet',index=False)
        rebuilt=p.groupby('date').market_value.sum().reindex(d.date,fill_value=0).to_numpy()+d.cash.to_numpy()+d.profit_reserve.to_numpy()
        assert np.allclose(rebuilt,d.equity)
        peak=np.maximum.accumulate(np.r_[1.,d.equity.to_numpy()])[1:]
        m=dict(top_pct=pct,cumulative_return=float(d.cumulative_return.iloc[-1]),annual_simple=float(d.cumulative_return.iloc[-1]*252/len(d)),max_drawdown=float((d.equity/peak-1).min()),max_loss_from_peak_initial=float((d.equity-peak).min()),days=len(d),start=str(d.date.min().date()),end=str(d.date.max().date()),open_positions=int((p.date==d.date.max()).sum()),stale_end=int(d.stale_positions.iloc[-1]))
        metrics.append(m); print(m,flush=True)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf8')
    from .report import _svg_lines
    body='<html><meta charset="utf-8"><h1>RegimeMoE: fixed-share ledger</h1><p>Five sleeves with separate cash reserves. This diagnostic assumes zero fees and no price-limit filter.</p>'
    body+=pd.DataFrame(metrics).to_html(index=False)
    for pct in [5,10,20]:
        d=pd.read_parquet(out/f'top{pct}_daily.parquet');d['model']='B5'
        body+=_svg_lines(d,'date','cumulative_return',['model'],f'Top{pct}% 累计盈亏 / 初始本金')
    body+='<p>缺少成交价格时保留持仓并使用上次价格估值；仍陈旧的持仓使期末估值存在不确定性。此为历史走步研究，未模拟容量。</p></html>'
    (root/'regime_moe_v2_dashboard.html').write_text(body,encoding='utf8')

if __name__=='__main__': main()

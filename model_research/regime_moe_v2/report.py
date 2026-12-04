from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _svg_lines(frame: pd.DataFrame, x: str, y: str, group: list[str], title: str) -> str:
    """Render evaluator-owned time series as a compact, dependency-free SVG."""
    if frame.empty or y not in frame.columns:
        return "<p>该图所需产物尚未生成。</p>"
    width, height, pad = 1180, 280, 38
    data=[]
    for key, g in frame.groupby(group, sort=True):
        g=g[[x,y]].dropna().sort_values(x)
        if not g.empty: data.append((" / ".join(map(str,key if isinstance(key,tuple) else (key,))),g))
    if not data: return "<p>该图没有可用数据。</p>"
    vals=np.concatenate([g[y].to_numpy(float) for _,g in data]);lo,hi=float(vals.min()),float(vals.max())
    if np.isclose(lo,hi): lo-=1;hi+=1
    colors=("#0f766e","#2563eb","#b45309","#be123c","#7c3aed","#0891b2","#4d7c0f","#9333ea")
    paths=[];legend=[]
    for j,(name,g) in enumerate(data[:8]):
        xx=np.linspace(pad,width-10,len(g)); yy=10+(height-pad-10)*(hi-g[y].to_numpy(float))/(hi-lo)
        d=" ".join(("M" if i==0 else "L")+f"{a:.1f},{b:.1f}" for i,(a,b) in enumerate(zip(xx,yy)))
        color=colors[j];paths.append(f"<path d='{d}' fill='none' stroke='{color}' stroke-width='1.4'/>")
        legend.append(f"<span style='color:{color}'>■</span> {html.escape(name)}")
    return f"<div class='chart-title'>{html.escape(title)}　[{lo:.4f}, {hi:.4f}]</div><svg viewBox='0 0 {width} {height}' class='chart'><path d='M{pad},10 V{height-pad} H{width-10}' stroke='#94a3b8' fill='none'/>{''.join(paths)}</svg><p class='legend'>{'　'.join(legend)}</p>"


def build_report(out_dir: str | Path) -> Path:
    root=Path(out_dir); metrics=json.loads((root/"metrics.json").read_text(encoding="utf-8"))
    audit=json.loads((root/"data_audit.json").read_text(encoding="utf-8")); verify=json.loads((root/"verification.json").read_text(encoding="utf-8"))
    ranking=pd.DataFrame(metrics["ranking"]); portfolio=pd.DataFrame(metrics["portfolio"])
    # The current single-model dashboard deliberately omits the equal-universe
    # benchmark and its relative-return derivatives.
    portfolio=portfolio.drop(columns=["relative_final_nav", "information_ratio"], errors="ignore")
    rank_ic=pd.read_parquet(root/"rank_ic_daily.parquet") if (root/"rank_ic_daily.parquet").exists() else pd.DataFrame()
    portfolio_daily=pd.read_parquet(root/"portfolio_daily.parquet") if (root/"portfolio_daily.parquet").exists() else pd.DataFrame()
    nav=portfolio_daily.query("cost_bps == 0 and top_pct == 0.2") if not portfolio_daily.empty else portfolio_daily
    if not nav.empty:
        nav_pct = 0.2
    elif not portfolio_daily.empty and portfolio_daily.cost_bps.eq(0).any():
        nav_pct = float(portfolio_daily.loc[portfolio_daily.cost_bps.eq(0), "top_pct"].dropna().iloc[0])
        nav = portfolio_daily.query("cost_bps == 0 and top_pct == @nav_pct")
    else:
        nav_pct = 0.2
    def table(d): return d.to_html(index=False,border=0,float_format=lambda x:f"{x:.6f}") if not d.empty else "<p>无数据</p>"
    body=f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>RegimeMoE v2 可信评估</title>
<style>body{{font:14px Segoe UI,Microsoft YaHei,sans-serif;max-width:1500px;margin:auto;padding:24px;color:#202622}}table{{border-collapse:collapse;width:100%;margin:12px 0}}th,td{{border-bottom:1px solid #ddd;padding:7px;text-align:right}}th:first-child,td:first-child{{text-align:left}}.ok{{color:#176b52}}.bad{{color:#a33}}code{{background:#f2f4f3;padding:2px 4px}}.chart{{width:100%;height:280px;background:#fff;border:1px solid #dce4e4}}.chart-title{{margin-top:14px;font-weight:600}}.legend{{font-size:12px;color:#526}}</style></head><body>
<h1>RegimeMoE v2 · 真实 Open 5m VWAP 评估</h1><p>样本性质：历史走步研究。收益由统一评价器产物读取，页面不重新计算收益。</p>
<p>数据审计：<b class={'ok' if audit['status']=='ok' else 'bad'}>{html.escape(audit['status'])}</b>　验证：<b class={'ok' if verify['status']=='ok' else 'bad'}>{html.escape(verify['status'])}</b></p>
<h2>中性化全截面排序</h2>{_svg_lines(rank_ic,'date','rank_ic',['model_id','seed'],'每日中性化 RankIC')}{table(ranking)}<h2>持仓账本回测</h2>{_svg_lines(nav,'date','nav',['model_id','seed'],f'Top{nav_pct:.0%}、0bp 持仓账本净值')}{table(portfolio)}
<h2>口径</h2><p>信号日收盘排名；次日首五分钟 VWAP 买入；第六个交易日首五分钟 VWAP 计划退出。回测图使用逐日持仓账本净值。价格限制设置见本次运行配置。</p>
</body></html>"""
    path=root/"regime_moe_v2_dashboard.html";path.write_text(body,encoding="utf-8");return path

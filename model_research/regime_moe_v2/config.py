from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclasses.dataclass(frozen=True)
class V2Config:
    signal_panel: str
    minute_root: str
    daily_price_root: str
    calendar_path: str
    stock_basic_path: str
    open5m_cache_path: str
    stock_profile_path: str
    limit_price_path: str
    output_root: str
    factor_manifest: str
    factor_cols: tuple[str, ...]
    oos_start: str = "2020-01-01"
    oos_end: str | None = None
    horizon: int = 5
    universe_size: int = 3800
    minute_bar_semantics: str = "start_labeled"
    vwap_start: str = "09:30:00"
    vwap_end_exclusive: str = "09:35:00"
    volume_unit: str = "shares"
    amount_unit: str = "yuan"
    validation_days: int = 120
    max_epochs: int = 100
    patience: int = 10
    date_batch_size: int = 8
    seeds: tuple[int, ...] = (42, 2026, 3407)
    model_ids: tuple[str, ...] = ("B5_dynamic_gate",)
    costs_bps: tuple[float, ...] = (0.0, 10.0, 20.0, 30.0)
    top_pcts: tuple[float, ...] = (.05, .10, .20)
    entry_policy: str = "all_5m_at_limit_up_blocked"
    exit_policy: str = "delay_until_first_sellable_open5m"
    limit_price_mode: str = "infer_from_reference_and_open5m"
    execution_price_source: str = "raw_minute"
    neutralize: bool = True
    research_sample_label: str = "historical_walkforward_research"

    def validate(self) -> None:
        if not self.factor_cols:
            raise ValueError("factor_cols cannot be empty")
        if self.horizon != 5:
            raise ValueError("v2 fixed contract currently requires horizon=5")
        if self.minute_bar_semantics not in {"start_labeled", "end_labeled"}:
            raise ValueError("minute_bar_semantics must be start_labeled or end_labeled")
        if self.volume_unit not in {"shares", "hands"} or self.amount_unit not in {"yuan", "thousand_yuan"}:
            raise ValueError("unsupported minute unit declaration")
        if self.validation_days < 120:
            raise ValueError("validation_days must be at least 120")
        if self.entry_policy != "all_5m_at_limit_up_blocked":
            raise ValueError("unsupported entry policy")
        if self.exit_policy != "delay_until_first_sellable_open5m":
            raise ValueError("unsupported exit policy")
        if self.limit_price_mode not in {"disabled", "infer_from_reference_and_open5m", "authoritative_table"}:
            raise ValueError("unsupported limit_price_mode")
        if self.execution_price_source not in {"raw_minute", "validated_open5m_cache"}:
            raise ValueError("unsupported execution_price_source")
        if self.model_ids != ("B5_dynamic_gate",):
            raise ValueError("v2 current training contract supports only B5_dynamic_gate")

    def canonical(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def config_hash(self) -> str:
        raw = json.dumps(self.canonical(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def load_config(path: str | Path) -> V2Config:
    p = Path(path).resolve()
    raw = json.loads(p.read_text(encoding="utf-8"))
    for key in ("factor_cols", "seeds", "model_ids", "costs_bps", "top_pcts"):
        if key in raw:
            raw[key] = tuple(raw[key])
    cfg = V2Config(**raw)
    cfg.validate()
    return cfg

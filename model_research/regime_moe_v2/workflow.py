"""Share the stage implementation across the module CLI and project entry points."""

import json
from pathlib import Path

from .data import audit_data, build_execution_prices, build_labels, verify_data
from .evaluation import evaluate_all
from .io import require_artifacts, write_json
from .modeling import train_baselines
from .report import build_report


PREPARATION = ("audit", "prices", "labels", "verify")
STAGES = (*PREPARATION, "train", "backtest", "baselines", "report", "gate", "windows", "heads", "factors", "capacity")


def run_directory(config):
    return Path(config.output_root) / config.config_hash()[:16]


def register(root, config, stage, status, detail=None):
    path = root / "experiment_registry.json"
    if path.exists():
        registry = json.loads(path.read_text(encoding="utf-8"))
    else:
        registry = {"run_id": root.name, "config_hash": config.config_hash(), "experiments": []}
    registry["experiments"].append({"stage": stage, "status": status, "detail": detail})
    write_json(path, registry)


def train(config, root):
    required = ("verification.json", "signal_panel.parquet", "labels.parquet", "execution_prices.parquet")
    require_artifacts(root, required)
    verification = json.loads((root / "verification.json").read_text(encoding="utf-8"))
    if verification["status"] != "ok":
        raise ValueError(f"data verification failed: {verification.get('failures', [])}")
    train_baselines(config, root)


def backtest(config, root):
    require_artifacts(root, ("scores_oos.parquet", "labels.parquet", "execution_prices.parquet"))
    evaluate_all(config, root)
    build_report(root)


def audit(config, root):
    result = audit_data(config, root)
    if result["status"] != "ok":
        raise ValueError(f"data audit failed: {result.get('errors', [])}")


def run_stage(config, stage):
    root = run_directory(config)
    root.mkdir(parents=True, exist_ok=True)
    try:
        if stage == "audit":
            audit(config, root)
        elif stage == "prices":
            require_artifacts(root, ("data_audit.json",))
            build_execution_prices(config, root)
        elif stage == "labels":
            require_artifacts(root, ("execution_prices.parquet",))
            build_labels(config, root)
        elif stage == "verify":
            require_artifacts(root, ("data_audit.json", "execution_prices.parquet", "labels.parquet"))
            verify_data(config, root)
        elif stage == "train":
            train(config, root)
        elif stage == "backtest":
            backtest(config, root)
        elif stage == "baselines":
            train(config, root)
            backtest(config, root)
        elif stage == "report":
            require_artifacts(root, ("metrics.json", "verification.json"))
            build_report(root)
        else:
            raise NotImplementedError(f"stage {stage} requires a baseline promotion decision")
        register(root, config, stage, "complete")
    except Exception as error:
        register(root, config, stage, "blocked", str(error))
        raise
    return root

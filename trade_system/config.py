"""Typed settings for the trade system.

`load_config` merges ``config/settings.json`` over `DEFAULTS`, rejects unknown keys, and returns
one immutable `Settings` tree whose sections are owned by the modules that use them.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parent.parent


class SettingsError(ValueError):
    """Raised when settings contain unknown keys or malformed sections."""


DEFAULTS: dict[str, Any] = {
    "capital": {
        "portfolio_file": "Portfolio-export.xlsx",
        "cash_toman": 400_000_000,
        "repay_toman": 400_000_000,
        "rial_per_toman": 10,
        "deadline_jalali": "1405/11/28",
        "deployment_tranches": [0.5, 0.5],
        "deployment_interval_sessions": 5,
    },
    "goal": {
        "target_return": 0.15,
    },
    "risk": {
        "small_position_pct": 0.02,
        "stop_loss_pct": 0.09,
        "atr_period": 14,
        "atr_multiplier": 2.0,
        "trailing_high_days": 60,
        "drawdown_halt_new_buys": 0.10,
        "drawdown_reduce_risk": 0.12,
        "drawdown_hard_stop": 0.15,
        "reduce_risk_target_exposure": 0.70,
        "min_cash_pct": 0.10,
        "regime_fast_ma": 50,
        "regime_slow_ma": 200,
        "regime_equity_cap_below_fast": 0.70,
        "regime_equity_cap_below_slow": 0.50,
    },
    "target": {
        "max_positions": 10,
        "max_position_pct": 0.20,
        "max_sector_pct": 0.35,
        "hold_buffer_rank": 0,
        "min_trade_weight_diff": 0.0,
    },
    "gate": {
        "min_hit_rate": 0.40,
        "min_median_3m_return": 0.0,
        "hard_drawdown_gate": 0.15,
        "cash_benchmark_annual_return": 0.20,
    },
    "deadline": {
        "liquidation_start_days_before": 7,
        "liquidation_finish_sessions_before": 3,
    },
    "costs": {
        "fee_buy": 0.005,
        "fee_sell": 0.005,
        "sale_tax": 0.005,
        "slippage": 0.0025,
    },
    "universe": {
        "exclude_bottom_mcap_pct": 0.20,
        "min_adv_toman": 500_000_000,
        "min_history_days": 260,
        "max_universe_symbols": 220,
        "include_etfs": True,
        "etf_max_per_category": 3,
    },
    "model": {
        "momentum_lookbacks": [63, 126, 252],
        "trend_short_ma": 50,
        "trend_long_ma": 200,
        "vol_lookback": 60,
        "liquidity_lookback": 20,
        "factor_weight_candidates": [
            {"momentum": 0.30, "trend": 0.25, "vol_mom": 0.20, "liquidity": 0.10, "low_vol": 0.15},
            {"momentum": 0.25, "trend": 0.30, "vol_mom": 0.15, "liquidity": 0.15, "low_vol": 0.15},
            {"momentum": 0.35, "trend": 0.20, "vol_mom": 0.15, "liquidity": 0.15, "low_vol": 0.15},
            {"momentum": 0.20, "trend": 0.25, "vol_mom": 0.25, "liquidity": 0.10, "low_vol": 0.20},
            {"momentum": 0.20, "trend": 0.20, "vol_mom": 0.20, "liquidity": 0.20, "low_vol": 0.20},
        ],
    },
    "backtest": {
        "start_date": "2021-12-20",
        "end_date": "2026-12-20",
        "train_months": 24,
        "test_months": 6,
        "rebalance_decision_weekday": 2,
        "rebalance_every_n_weeks": 2,
        "trailing_stops": True,
        "benchmark_symbol": "TEDPIX",
        "equal_weight_benchmark_symbol": "TEDPIX_EW",
    },
    "data": {
        "provider": "brsapi",
    },
    "brsapi": {
        "base_url": "https://api.brsapi.ir/Tsetmc",
        "timeout_seconds": 45,
        "min_interval_seconds": 0.35,
        "max_retries": 4,
        "cache_dir": "data/cache",
        "api_key": "",
    },
    "tsetmc": {
        "base_url": "https://cdn.tsetmc.com/api",
        "timeout_seconds": 45,
        "min_interval_seconds": 0.35,
        "max_retries": 4,
        "cache_dir": "data/cache/tsetmc",
        "user_agent": "",
        "proxy_url": "",
        "enrich_missing_info": True,
        "enrich_max_instruments": 200,
        "enrich_min_trade_value_rial": 5_000_000_000,
        "index_ins_codes": {
            "TEDPIX": "32097828799138957",
            "TEDPIX_EW": "67130298613737946",
        },
    },
}

# Settings whose JSON objects have user-defined keys instead of a fixed schema.
FREE_MAPPING_PATHS = {"tsetmc.index_ins_codes"}


@dataclass(frozen=True)
class CapitalSettings:
    portfolio_file: str
    cash_toman: float
    repay_toman: float
    rial_per_toman: float
    deadline_jalali: str
    deployment_tranches: tuple[float, ...]
    deployment_interval_sessions: int


@dataclass(frozen=True)
class GoalSettings:
    target_return: float


@dataclass(frozen=True)
class RiskSettings:
    small_position_pct: float
    stop_loss_pct: float
    atr_period: int
    atr_multiplier: float
    trailing_high_days: int
    drawdown_halt_new_buys: float
    drawdown_reduce_risk: float
    drawdown_hard_stop: float
    reduce_risk_target_exposure: float
    min_cash_pct: float
    regime_fast_ma: int
    regime_slow_ma: int
    regime_equity_cap_below_fast: float
    regime_equity_cap_below_slow: float


@dataclass(frozen=True)
class TargetSettings:
    max_positions: int
    max_position_pct: float
    max_sector_pct: float
    hold_buffer_rank: int
    min_trade_weight_diff: float


@dataclass(frozen=True)
class GateSettings:
    min_hit_rate: float
    min_median_3m_return: float
    hard_drawdown_gate: float
    cash_benchmark_annual_return: float


@dataclass(frozen=True)
class DeadlineSettings:
    liquidation_start_days_before: int
    liquidation_finish_sessions_before: int


@dataclass(frozen=True)
class CostsSettings:
    fee_buy: float
    fee_sell: float
    sale_tax: float
    slippage: float

    @property
    def buy_factor(self) -> float:
        """Multiplier applied to a buy's gross value to get its cash cost."""
        return 1.0 + self.fee_buy + self.slippage

    @property
    def sell_factor(self) -> float:
        """Multiplier applied to a sell's gross value to get its cash proceeds."""
        return 1.0 - self.fee_sell - self.sale_tax - self.slippage


@dataclass(frozen=True)
class UniverseSettings:
    exclude_bottom_mcap_pct: float
    min_adv_toman: float
    min_history_days: int
    max_universe_symbols: int
    include_etfs: bool
    etf_max_per_category: int


@dataclass(frozen=True)
class ModelSettings:
    momentum_lookbacks: tuple[int, ...]
    trend_short_ma: int
    trend_long_ma: int
    vol_lookback: int
    liquidity_lookback: int
    factor_weight_candidates: tuple[dict[str, float], ...]


@dataclass(frozen=True)
class BacktestSettings:
    start_date: str
    end_date: str
    train_months: int
    test_months: int
    rebalance_decision_weekday: int
    rebalance_every_n_weeks: int
    trailing_stops: bool
    benchmark_symbol: str
    equal_weight_benchmark_symbol: str


@dataclass(frozen=True)
class DataSettings:
    provider: str


@dataclass(frozen=True)
class BrsapiSettings:
    base_url: str
    timeout_seconds: float
    min_interval_seconds: float
    max_retries: int
    cache_dir: str
    api_key: str = ""


@dataclass(frozen=True)
class TsetmcSettings:
    base_url: str
    timeout_seconds: float
    min_interval_seconds: float
    max_retries: int
    cache_dir: str
    user_agent: str
    proxy_url: str
    enrich_missing_info: bool
    enrich_max_instruments: int
    enrich_min_trade_value_rial: float
    index_ins_codes: Mapping[str, str]


@dataclass(frozen=True)
class Settings:
    root: Path
    capital: CapitalSettings
    goal: GoalSettings
    risk: RiskSettings
    target: TargetSettings
    gate: GateSettings
    deadline: DeadlineSettings
    costs: CostsSettings
    universe: UniverseSettings
    model: ModelSettings
    backtest: BacktestSettings
    data: DataSettings
    brsapi: BrsapiSettings
    tsetmc: TsetmcSettings

    def resolve_path(self, relative: str | Path) -> Path:
        path = Path(relative)
        return path if path.is_absolute() else self.root / path

    @property
    def brsapi_key(self) -> str:
        return os.environ.get("BRSAPI_KEY", "").strip() or self.brsapi.api_key.strip()

    @property
    def iran_proxy_url(self) -> str:
        return (
            os.environ.get("IRAN_PROXY_URL", "").strip()
            or os.environ.get("TSETMC_PROXY_URL", "").strip()
            or self.tsetmc.proxy_url.strip()
        )


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _validate(loaded: Mapping[str, Any], prefix: str = "") -> None:
    for key, value in loaded.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if not prefix:
            if key not in DEFAULTS:
                raise SettingsError(f"Unknown setting section: {key}")
            default = DEFAULTS[key]
        else:
            node: Any = DEFAULTS
            for part in prefix.split("."):
                node = node[part]
            if not isinstance(node, Mapping) or key not in node:
                raise SettingsError(f"Unknown setting: {path}")
            default = node[key]
        if path in FREE_MAPPING_PATHS:
            if not isinstance(value, Mapping):
                raise SettingsError(f"Setting {path} must be an object")
            continue
        if isinstance(default, Mapping):
            if not isinstance(value, Mapping):
                raise SettingsError(f"Setting {path} must be an object")
            _validate(value, path)
        elif isinstance(value, Mapping):
            raise SettingsError(f"Setting {path} must not be an object")


def _build(merged: dict[str, Any], root: Path) -> Settings:
    capital = merged["capital"]
    risk = merged["risk"]
    target = merged["target"]
    gate = merged["gate"]
    deadline = merged["deadline"]
    costs = merged["costs"]
    universe = merged["universe"]
    model = merged["model"]
    backtest = merged["backtest"]
    brsapi = merged["brsapi"]
    tsetmc = merged["tsetmc"]
    return Settings(
        root=Path(root),
        capital=CapitalSettings(
            portfolio_file=str(capital["portfolio_file"]),
            cash_toman=float(capital["cash_toman"]),
            repay_toman=float(capital["repay_toman"]),
            rial_per_toman=float(capital["rial_per_toman"]),
            deadline_jalali=str(capital["deadline_jalali"]),
            deployment_tranches=tuple(float(x) for x in capital["deployment_tranches"]),
            deployment_interval_sessions=int(capital["deployment_interval_sessions"]),
        ),
        goal=GoalSettings(target_return=float(merged["goal"]["target_return"])),
        risk=RiskSettings(
            small_position_pct=float(risk["small_position_pct"]),
            stop_loss_pct=float(risk["stop_loss_pct"]),
            atr_period=int(risk["atr_period"]),
            atr_multiplier=float(risk["atr_multiplier"]),
            trailing_high_days=int(risk["trailing_high_days"]),
            drawdown_halt_new_buys=float(risk["drawdown_halt_new_buys"]),
            drawdown_reduce_risk=float(risk["drawdown_reduce_risk"]),
            drawdown_hard_stop=float(risk["drawdown_hard_stop"]),
            reduce_risk_target_exposure=float(risk["reduce_risk_target_exposure"]),
            min_cash_pct=float(risk["min_cash_pct"]),
            regime_fast_ma=int(risk["regime_fast_ma"]),
            regime_slow_ma=int(risk["regime_slow_ma"]),
            regime_equity_cap_below_fast=float(risk["regime_equity_cap_below_fast"]),
            regime_equity_cap_below_slow=float(risk["regime_equity_cap_below_slow"]),
        ),
        target=TargetSettings(
            max_positions=int(target["max_positions"]),
            max_position_pct=float(target["max_position_pct"]),
            max_sector_pct=float(target["max_sector_pct"]),
            hold_buffer_rank=int(target["hold_buffer_rank"]),
            min_trade_weight_diff=float(target["min_trade_weight_diff"]),
        ),
        gate=GateSettings(
            min_hit_rate=float(gate["min_hit_rate"]),
            min_median_3m_return=float(gate["min_median_3m_return"]),
            hard_drawdown_gate=float(gate["hard_drawdown_gate"]),
            cash_benchmark_annual_return=float(gate["cash_benchmark_annual_return"]),
        ),
        deadline=DeadlineSettings(
            liquidation_start_days_before=int(deadline["liquidation_start_days_before"]),
            liquidation_finish_sessions_before=int(deadline["liquidation_finish_sessions_before"]),
        ),
        costs=CostsSettings(
            fee_buy=float(costs["fee_buy"]),
            fee_sell=float(costs["fee_sell"]),
            sale_tax=float(costs["sale_tax"]),
            slippage=float(costs["slippage"]),
        ),
        universe=UniverseSettings(
            exclude_bottom_mcap_pct=float(universe["exclude_bottom_mcap_pct"]),
            min_adv_toman=float(universe["min_adv_toman"]),
            min_history_days=int(universe["min_history_days"]),
            max_universe_symbols=int(universe["max_universe_symbols"]),
            include_etfs=bool(universe["include_etfs"]),
            etf_max_per_category=int(universe["etf_max_per_category"]),
        ),
        model=ModelSettings(
            momentum_lookbacks=tuple(int(x) for x in model["momentum_lookbacks"]),
            trend_short_ma=int(model["trend_short_ma"]),
            trend_long_ma=int(model["trend_long_ma"]),
            vol_lookback=int(model["vol_lookback"]),
            liquidity_lookback=int(model["liquidity_lookback"]),
            factor_weight_candidates=tuple(dict(w) for w in model["factor_weight_candidates"]),
        ),
        backtest=BacktestSettings(
            start_date=str(backtest["start_date"]),
            end_date=str(backtest["end_date"]),
            train_months=int(backtest["train_months"]),
            test_months=int(backtest["test_months"]),
            rebalance_decision_weekday=int(backtest["rebalance_decision_weekday"]),
            rebalance_every_n_weeks=int(backtest["rebalance_every_n_weeks"]),
            trailing_stops=bool(backtest["trailing_stops"]),
            benchmark_symbol=str(backtest["benchmark_symbol"]),
            equal_weight_benchmark_symbol=str(backtest["equal_weight_benchmark_symbol"]),
        ),
        data=DataSettings(provider=str(merged["data"]["provider"])),
        brsapi=BrsapiSettings(
            base_url=str(brsapi["base_url"]),
            timeout_seconds=float(brsapi["timeout_seconds"]),
            min_interval_seconds=float(brsapi["min_interval_seconds"]),
            max_retries=int(brsapi["max_retries"]),
            cache_dir=str(brsapi["cache_dir"]),
            api_key=str(brsapi.get("api_key", "")),
        ),
        tsetmc=TsetmcSettings(
            base_url=str(tsetmc["base_url"]),
            timeout_seconds=float(tsetmc["timeout_seconds"]),
            min_interval_seconds=float(tsetmc["min_interval_seconds"]),
            max_retries=int(tsetmc["max_retries"]),
            cache_dir=str(tsetmc["cache_dir"]),
            user_agent=str(tsetmc["user_agent"]),
            proxy_url=str(tsetmc["proxy_url"]),
            enrich_missing_info=bool(tsetmc["enrich_missing_info"]),
            enrich_max_instruments=int(tsetmc["enrich_max_instruments"]),
            enrich_min_trade_value_rial=float(tsetmc["enrich_min_trade_value_rial"]),
            index_ins_codes=dict(tsetmc["index_ins_codes"]),
        ),
    )


def build_settings(overrides: Mapping[str, Any] | None = None, root: Path = ROOT) -> Settings:
    """Build settings from DEFAULTS merged with overrides; used by tests and loaders."""
    loaded = dict(overrides or {})
    _validate(loaded)
    return _build(_deep_merge(DEFAULTS, loaded), Path(root))


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from .env into os.environ without overriding existing values."""
    env_path = path or (ROOT / ".env")
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: str | Path | None = None) -> Settings:
    """Load settings from ``config/settings.json`` (or an explicit path) over DEFAULTS."""
    cfg_path = Path(path) if path else ROOT / "config" / "settings.json"
    loaded: dict[str, Any] = {}
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise SettingsError(f"{cfg_path} must contain a JSON object")
        loaded = raw
    settings = build_settings(loaded, root=ROOT)
    load_dotenv(ROOT / ".env")
    return settings

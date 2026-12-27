from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trade_system.backtest import max_drawdown, sharpe_ratio  # noqa: E402
from trade_system.config import Settings, load_config  # noqa: E402
from trade_system.data_store import load_panels  # noqa: E402
from trade_system.risk_policy import RiskPolicy  # noqa: E402

RSI_PERIOD = 14
VOLUME_MULTIPLE = 1.5
PULLBACK_TOLERANCE = 0.03
PULLBACK_RSI_MIN = 35.0
PULLBACK_RSI_MAX = 55.0
MIN_LIVE_TRADE_VALUE_RIAL = 1e10


def rsi_panel(close: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain > 0.0)), 100.0)
    rsi = rsi.where(~((avg_loss == 0.0) & (avg_gain == 0.0)), 50.0)
    return rsi


def build_indicators(panels: dict[str, pd.DataFrame], config: Settings) -> dict[str, pd.DataFrame]:
    close = panels["close"].astype(float).ffill()
    high = panels["high"].astype(float).reindex(close.index).ffill()
    volume = panels["volume"].astype(float).reindex(close.index).fillna(0.0)
    turnover = panels.get("turnover", close * volume).astype(float).reindex(close.index).fillna(0.0)

    sma20 = close.rolling(20, min_periods=10).mean()
    sma50 = close.rolling(50, min_periods=25).mean()
    sma200 = close.rolling(200, min_periods=100).mean()
    atr = RiskPolicy(config).atr_panel(panels)
    rsi = rsi_panel(close, RSI_PERIOD)
    high20_prev = high.shift(1).rolling(20, min_periods=10).max()
    high50_prev = high.shift(1).rolling(50, min_periods=25).max()
    vol_avg20 = volume.rolling(20, min_periods=10).mean()
    adv20 = turnover.rolling(20, min_periods=10).median()
    mom63 = close.pct_change(63, fill_method=None)
    mom126 = close.pct_change(126, fill_method=None)
    vol60 = close.pct_change(fill_method=None).rolling(60, min_periods=30).std() * np.sqrt(252.0)
    return {
        "close": close,
        "high": high,
        "volume": volume,
        "sma20": sma20,
        "sma50": sma50,
        "sma200": sma200,
        "atr": atr,
        "rsi": rsi,
        "high20_prev": high20_prev,
        "high50_prev": high50_prev,
        "vol_avg20": vol_avg20,
        "adv20": adv20,
        "mom63": mom63,
        "mom126": mom126,
        "vol60": vol60,
    }


def build_entry_signals(
    indicators: dict[str, pd.DataFrame],
    config: Settings,
    mode: str,
    min_adv_toman: float | None = None,
    breakout_lookback: int = 20,
    volume_multiple: float | None = None,
    pullback_tolerance: float | None = None,
) -> pd.DataFrame:
    close = indicators["close"]
    sma20 = indicators["sma20"]
    sma50 = indicators["sma50"]
    sma200 = indicators["sma200"]
    rsi = indicators["rsi"]
    high20_prev = indicators["high20_prev"]
    vol_avg20 = indicators["vol_avg20"]
    volume = indicators["volume"]
    adv20 = indicators["adv20"]

    min_adv = float(min_adv_toman if min_adv_toman is not None else config.universe.min_adv_toman)
    trend = (close > sma200) & (sma50 > sma200) & (adv20 >= min_adv) & (close > 0)
    vol_mult = float(volume_multiple if volume_multiple is not None else VOLUME_MULTIPLE)
    high_prev = indicators.get(f"high{breakout_lookback}_prev", high20_prev)
    breakout = trend & (close > high_prev) & (vol_avg20 > 0) & (volume > vol_mult * vol_avg20)
    tolerance = float(pullback_tolerance if pullback_tolerance is not None else PULLBACK_TOLERANCE)
    rsi_min = PULLBACK_RSI_MIN
    rsi_max = PULLBACK_RSI_MAX
    pullback = (
        trend
        & (close > sma50)
        & (close >= sma20 * (1.0 - tolerance))
        & (close <= sma20 * (1.0 + tolerance))
        & (rsi >= rsi_min)
        & (rsi <= rsi_max)
        & (close > close.shift(1))
    )
    if mode == "breakout":
        return breakout.fillna(False)
    if mode == "pullback":
        return pullback.fillna(False)
    if mode == "combined":
        return (breakout | pullback).fillna(False)
    raise ValueError(f"Unknown swing mode: {mode}")


def market_filter_series(benchmark: pd.DataFrame | None, index: pd.DatetimeIndex, config: Settings) -> pd.Series:
    symbol = config.backtest.benchmark_symbol
    if benchmark is None or symbol not in benchmark.columns:
        return pd.Series(True, index=index)
    series = benchmark[symbol].astype(float).sort_index().ffill().reindex(index).ffill()
    ma = series.rolling(200, min_periods=100).mean()
    return (series > ma).fillna(False)


def _trade_price(
    date: pd.Timestamp,
    symbol: str,
    open_panel: pd.DataFrame,
    close_panel: pd.DataFrame,
    volume_panel: pd.DataFrame,
) -> float | None:
    price = np.nan
    if symbol in open_panel.columns and date in open_panel.index:
        price = open_panel.at[date, symbol]
    if pd.isna(price) or price <= 0:
        if symbol in close_panel.columns and date in close_panel.index:
            price = close_panel.at[date, symbol]
    if pd.isna(price) or price <= 0:
        return None
    if symbol in volume_panel.columns and date in volume_panel.index:
        volume = volume_panel.at[date, symbol]
        if pd.notna(volume) and volume <= 0:
            return None
    return float(price)


def simulate_swing(
    panels: dict[str, pd.DataFrame],
    indicators: dict[str, pd.DataFrame],
    signals: pd.DataFrame,
    scores: pd.DataFrame,
    sectors: dict[str, str],
    eligible_symbols: set[str],
    benchmark_ok: pd.Series,
    start: pd.Timestamp,
    end: pd.Timestamp,
    config: Settings,
    params: dict[str, Any],
) -> dict[str, Any]:
    close = indicators["close"]
    open_panel = panels["open"].astype(float).reindex(close.index)
    volume_panel = indicators["volume"]
    atr_panel_df = indicators["atr"]
    sim_dates = close.index[(close.index >= start) & (close.index <= end)]
    if len(sim_dates) < 2:
        raise ValueError("Swing simulation window has too few days")

    fee_buy = config.costs.fee_buy
    fee_sell = config.costs.fee_sell
    sale_tax = config.costs.sale_tax
    slippage = config.costs.slippage
    buy_cost = fee_buy + slippage
    sell_cost = fee_sell + sale_tax + slippage

    max_positions = int(params.get("max_positions", 8))
    risk_per_trade_pct = float(params.get("risk_per_trade_pct", 0.01))
    max_position_pct = float(params.get("max_position_pct", 0.15))
    max_sector_pct = float(params.get("max_sector_pct", 0.35))
    initial_stop_atr_mult = float(params.get("initial_stop_atr_mult", 2.0))
    trail_atr_mult = float(params.get("trail_atr_mult", 2.5))
    take_profit_r = float(params.get("take_profit_r", 2.0))
    partial_fraction = float(params.get("partial_profit_fraction", 0.5))
    max_hold_days = int(params.get("max_hold_days", 30))
    cooldown_days = int(params.get("cooldown_days", 5))
    use_market_filter = bool(params.get("use_market_filter", True))
    max_new_per_day = int(params.get("max_new_per_day", 10_000))

    cash = 1.0
    positions: dict[str, dict[str, Any]] = {}
    pending_exits: dict[str, str] = {}
    pending_buys: list[dict[str, Any]] = []
    cooldown: dict[str, int] = {}
    trades: list[dict[str, Any]] = []
    closed_returns: list[float] = []
    holding_days: list[int] = []
    equity_records: list[float] = []
    exposures: list[float] = []
    cash_ratios: list[float] = []
    position_counts: list[int] = []
    cost_total = 0.0

    for date in sim_dates:
        for symbol in list(cooldown):
            cooldown[symbol] -= 1
            if cooldown[symbol] <= 0:
                cooldown.pop(symbol, None)

        # 1) Execute pending exits at the open.
        for symbol in list(pending_exits):
            if symbol not in positions:
                pending_exits.pop(symbol, None)
                continue
            action = pending_exits[symbol]
            price = _trade_price(date, symbol, open_panel, close, volume_panel)
            if price is None:
                continue
            pos = positions[symbol]
            if action == "full":
                sell_shares = pos["shares"]
            else:
                sell_shares = pos["shares"] * partial_fraction
            if sell_shares <= 1e-12:
                pending_exits.pop(symbol, None)
                continue
            gross = sell_shares * price
            proceeds = gross * (1.0 - sell_cost)
            cash += proceeds
            cost_total += gross * sell_cost
            pos["proceeds"] = pos.get("proceeds", 0.0) + proceeds
            pos["shares"] -= sell_shares
            trades.append(
                {
                    "date": date,
                    "symbol": symbol,
                    "action": "SELL",
                    "shares": float(sell_shares),
                    "price": price,
                    "value": float(gross),
                    "cost": float(gross * sell_cost),
                    "reason": pos.get("exit_reason", "partial"),
                }
            )
            if action == "full" or pos["shares"] <= 1e-12:
                if pos.get("shares", 0.0) > 1e-12:
                    # Keep the remaining shares only for partial exits.
                    pass
                else:
                    entry_cost = pos.get("entry_cost", 0.0)
                    proceeds_total = pos.get("proceeds", 0.0)
                    if entry_cost > 0:
                        closed_returns.append(proceeds_total / entry_cost - 1.0)
                    holding_days.append(int(pos["days_held"]))
                    del positions[symbol]
                    cooldown[symbol] = cooldown_days
                pending_exits.pop(symbol, None)
            else:
                pending_exits.pop(symbol, None)

        # 2) Execute pending entries at the open.
        if pending_buys:
            price_map: dict[str, float] = {}
            for symbol in positions:
                p = _trade_price(date, symbol, open_panel, close, volume_panel)
                if p is not None:
                    price_map[symbol] = p
            equity_open = cash + sum(
                pos["shares"] * price_map.get(symbol, pos["entry_price"])
                for symbol, pos in positions.items()
            )
            sector_values: dict[str, float] = {}
            for symbol, pos in positions.items():
                sector = sectors.get(symbol, "UNKNOWN")
                value = pos["shares"] * price_map.get(symbol, pos["entry_price"])
                sector_values[sector] = sector_values.get(sector, 0.0) + value

            for buy in pending_buys:
                if len(positions) >= max_positions:
                    break
                symbol = buy["symbol"]
                if symbol in positions or symbol not in eligible_symbols:
                    continue
                price = _trade_price(date, symbol, open_panel, close, volume_panel)
                if price is None:
                    continue
                atr_value = float(buy["atr"])
                if not np.isfinite(atr_value) or atr_value <= 0:
                    continue
                stop_distance = initial_stop_atr_mult * atr_value
                if stop_distance <= 0:
                    continue
                sector = sectors.get(symbol, "UNKNOWN")
                risk_budget = risk_per_trade_pct * equity_open
                shares = risk_budget / stop_distance
                shares = min(shares, max_position_pct * equity_open / price)
                sector_room = max_sector_pct * equity_open - sector_values.get(sector, 0.0)
                shares = min(shares, max(0.0, sector_room) / price)
                shares = min(shares, cash / (price * (1.0 + buy_cost)))
                if shares <= 1e-12:
                    continue
                gross = shares * price
                total_cost = gross * (1.0 + buy_cost)
                cash -= total_cost
                cost_total += gross * buy_cost
                positions[symbol] = {
                    "shares": float(shares),
                    "entry_price": float(price),
                    "entry_date": date,
                    "entry_cost": float(total_cost),
                    "proceeds": 0.0,
                    "stop_price": float(price - stop_distance),
                    "initial_risk": float(stop_distance),
                    "target_price": float(price + take_profit_r * stop_distance),
                    "highest_close": float(price),
                    "half_sold": False,
                    "days_held": 0,
                    "sector": sector,
                    "score": float(buy.get("score", np.nan)),
                }
                sector_values[sector] = sector_values.get(sector, 0.0) + gross
                trades.append(
                    {
                        "date": date,
                        "symbol": symbol,
                        "action": "BUY",
                        "shares": float(shares),
                        "price": float(price),
                        "value": float(gross),
                        "cost": float(gross * buy_cost),
                        "reason": "entry",
                    }
                )
            pending_buys = []

        # 3) Mark to market at the close.
        close_row = close.loc[date]
        equity = cash + sum(
            pos["shares"] * float(close_row.get(symbol, np.nan))
            for symbol, pos in positions.items()
            if pd.notna(close_row.get(symbol, np.nan))
        )
        equity_records.append(equity)
        exposures.append(1.0 - cash / equity if equity > 0 else 0.0)
        cash_ratios.append(cash / equity if equity > 0 else 0.0)
        position_counts.append(len(positions))

        # 4) Evaluate exits at the close.
        atr_row = atr_panel_df.loc[date] if date in atr_panel_df.index else pd.Series(dtype=float)
        for symbol, pos in list(positions.items()):
            if symbol in pending_exits:
                continue
            price = close_row.get(symbol, np.nan)
            if pd.isna(price):
                continue
            pos["days_held"] += 1
            pos["highest_close"] = max(pos["highest_close"], float(price))
            atr_value = atr_row.get(symbol, np.nan) if symbol in atr_row.index else np.nan
            if pd.notna(atr_value) and atr_value > 0:
                trail = pos["highest_close"] - trail_atr_mult * float(atr_value)
                pos["stop_price"] = max(pos["stop_price"], trail)
            if float(price) <= pos["stop_price"]:
                pos["exit_reason"] = "stop"
                pending_exits[symbol] = "full"
                continue
            if not pos["half_sold"] and float(price) >= pos["target_price"]:
                pos["half_sold"] = True
                pos["stop_price"] = max(pos["stop_price"], pos["entry_price"])
                pos["exit_reason"] = "take_profit"
                pending_exits[symbol] = "partial"
                continue
            if pos["days_held"] >= max_hold_days:
                pos["exit_reason"] = "time_stop"
                pending_exits[symbol] = "full"

        # 5) Generate next-day entry candidates.
        if use_market_filter and not bool(benchmark_ok.get(date, False)):
            continue
        full_exit_pending = sum(1 for action in pending_exits.values() if action == "full")
        slots = max_positions - (len(positions) - full_exit_pending)
        if slots <= 0:
            continue
        if date not in signals.index or date not in scores.index:
            continue
        signal_row = signals.loc[date]
        score_row = scores.loc[date]
        already = set(positions) | {buy["symbol"] for buy in pending_buys} | set(cooldown)
        candidates: list[tuple[float, str]] = []
        for symbol in score_row.index:
            if symbol in already or symbol not in eligible_symbols:
                continue
            if symbol not in signal_row.index or not bool(signal_row.get(symbol, False)):
                continue
            score = score_row.get(symbol, np.nan)
            if pd.notna(score):
                candidates.append((float(score), symbol))
        candidates.sort(reverse=True)
        for score, symbol in candidates[: min(slots, max_new_per_day)]:
            atr_value = atr_row.get(symbol, np.nan) if symbol in atr_row.index else np.nan
            if pd.isna(atr_value) or atr_value <= 0:
                continue
            pending_buys.append(
                {
                    "symbol": symbol,
                    "signal_date": date,
                    "atr": float(atr_value),
                    "score": float(score),
                }
            )

    equity_series = pd.Series(equity_records, index=sim_dates)
    total_return = float(equity_series.iloc[-1] / 1.0 - 1.0) if len(equity_series) else 0.0
    years = len(equity_series) / 252.0
    annualized = float((1.0 + total_return) ** (1.0 / years) - 1.0) if years > 0 else 0.0
    mean_equity = float(equity_series.mean()) if len(equity_series) else 0.0
    trades_df = pd.DataFrame(trades)
    sells = trades_df[trades_df["action"] == "SELL"] if not trades_df.empty else pd.DataFrame()
    stop_exits = int((sells["reason"] == "stop").sum()) if not sells.empty else 0
    target_exits = int((sells["reason"] == "take_profit").sum()) if not sells.empty else 0
    time_exits = int((sells["reason"] == "time_stop").sum()) if not sells.empty else 0
    return {
        "equity": equity_series,
        "trades": trades_df,
        "total_return": total_return,
        "annualized_return": annualized,
        "max_drawdown": max_drawdown(pd.Series([1.0] + equity_records)),
        "sharpe": sharpe_ratio(equity_series.pct_change()),
        "median_3m": float(equity_series.pct_change(63).dropna().median()) if len(equity_series) > 63 else 0.0,
        "avg_exposure": float(np.mean(exposures)) if exposures else 0.0,
        "avg_cash_pct": float(np.mean(cash_ratios)) if cash_ratios else 0.0,
        "avg_positions": float(np.mean(position_counts)) if position_counts else 0.0,
        "cost_drag": float(cost_total / mean_equity) if mean_equity > 0 else 0.0,
        "trades_count": int(len(trades_df)),
        "buys_count": int((trades_df["action"] == "BUY").sum()) if not trades_df.empty else 0,
        "stop_exits": stop_exits,
        "target_exits": target_exits,
        "time_exits": time_exits,
        "win_rate": float(np.mean([x > 0 for x in closed_returns])) if closed_returns else 0.0,
        "avg_holding_days": float(np.mean(holding_days)) if holding_days else 0.0,
        "open_positions_end": len(positions),
    }


def current_value_screen(
    snapshot: pd.DataFrame,
    config: Settings,
    indicators: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    df = snapshot.copy()
    if "instrument_kind" in df.columns:
        df = df[df["instrument_kind"].astype(str).str.lower().eq("stock")]
    for col in ["pe", "eps_rial", "mcap_rial", "trade_value_rial"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[
        df["pe"].notna()
        & (df["pe"] > 3.0)
        & (df["pe"] <= 40.0)
        & (df["eps_rial"].fillna(0) > 0)
    ].copy()
    if df.empty:
        return df
    df["sector_median_pe"] = df.groupby("sector")["pe"].transform("median")
    df["relative_pe"] = df["pe"] / df["sector_median_pe"]
    min_trade_value = MIN_LIVE_TRADE_VALUE_RIAL
    df = df[(df["trade_value_rial"].fillna(0) >= min_trade_value) & (df["relative_pe"] <= 0.8)].copy()
    if df.empty:
        return df

    if indicators is not None:
        tech_columns = {
            "tech_close": indicators["close"].ffill().iloc[-1],
            "tech_sma200": indicators["sma200"].ffill().iloc[-1],
            "tech_mom126": indicators["mom126"].ffill().iloc[-1],
            "tech_vol60": indicators["vol60"].ffill().iloc[-1],
        }
        for column, series in tech_columns.items():
            df[column] = df["symbol"].map(series.to_dict())
        df = df[
            df["tech_close"].notna()
            & df["tech_sma200"].notna()
            & (df["tech_close"] > df["tech_sma200"])
            & (df["tech_mom126"].fillna(0) > 0)
        ].copy()
        if df.empty:
            return df
        median_mcap = float(df["mcap_rial"].median())
        df = df[df["mcap_rial"].fillna(0) >= median_mcap].copy()
        if df.empty:
            return df
        value_score = 1.0 - df["relative_pe"].rank(pct=True, ascending=True)
        size_rank = df["mcap_rial"].rank(pct=True, ascending=True)
        mom_rank = df["tech_mom126"].rank(pct=True, ascending=True)
        lowvol_rank = (-df["tech_vol60"]).rank(pct=True, ascending=True)
        df["value_score"] = value_score
        df["quality_score"] = 0.4 * size_rank + 0.3 * mom_rank + 0.3 * lowvol_rank
        df["combined_score"] = 0.6 * value_score + 0.4 * df["quality_score"]
        df = df.sort_values("combined_score", ascending=False)
    else:
        df = df.sort_values("relative_pe", ascending=True)
    return df


def main() -> int:
    base = load_config()
    panels = load_panels(base)
    if not panels or panels.get("close", pd.DataFrame()).empty:
        raise RuntimeError("No price panels found; run `fetch` first")
    close = panels["close"].astype(float).ffill()
    universe = pd.read_csv(base.resolve_path("data/panels/universe.csv"))
    is_etf = universe["is_etf"].astype(str).str.lower().eq("true")
    eligible = universe["eligible_for_buy"].astype(str).str.lower().eq("true") if "eligible_for_buy" in universe.columns else pd.Series(True, index=universe.index)
    stocks = universe[(~is_etf) & eligible].copy()
    symbols = [s for s in stocks["symbol"].astype(str) if s in close.columns]
    sectors = dict(zip(stocks["symbol"].astype(str), stocks["sector"].astype(str)))
    eligible_symbols = set(symbols)

    benchmark_path = base.resolve_path("data/panels/benchmark.csv")
    benchmark = pd.read_csv(benchmark_path, index_col="date", parse_dates=["date"]) if benchmark_path.exists() else None
    indicators = build_indicators(panels, base)
    benchmark_ok = market_filter_series(benchmark, close.index, base)

    start = pd.Timestamp(str(base.get("backtest.start_date"))) + pd.DateOffset(
        months=int(base.get("backtest.train_months", 24))
    )
    end = pd.Timestamp(str(base.get("backtest.end_date")))

    default_params = {
        "max_positions": 8,
        "risk_per_trade_pct": 0.01,
        "max_position_pct": 0.15,
        "max_sector_pct": 0.35,
        "initial_stop_atr_mult": 2.0,
        "trail_atr_mult": 2.5,
        "take_profit_r": 2.0,
        "partial_profit_fraction": 0.5,
        "max_hold_days": 30,
        "cooldown_days": 5,
        "use_market_filter": True,
    }
    wide_params = {
        **default_params,
        "initial_stop_atr_mult": 2.5,
        "trail_atr_mult": 3.0,
        "take_profit_r": 3.0,
        "max_hold_days": 40,
    }

    results: list[dict[str, Any]] = []
    equity_map: dict[str, pd.Series] = {}
    score_map = {"mom63": indicators["mom63"], "mom126": indicators["mom126"]}

    def run_variant(
        name: str,
        mode: str,
        signals: pd.DataFrame,
        scores: pd.DataFrame,
        params: dict[str, Any],
        exit_name: str,
        signal_params: dict[str, Any] | None = None,
        score_mode: str = "mom63",
    ) -> None:
        print(f"Running {name} ...", flush=True)
        res = simulate_swing(
            panels,
            indicators,
            signals,
            scores,
            sectors,
            eligible_symbols,
            benchmark_ok,
            start,
            end,
            base,
            params,
        )
        equity_map[name] = res["equity"]
        row = {
            "variant": name,
            "mode": mode,
            "exit_profile": exit_name,
            "params": params,
            "signal_params": signal_params or {},
            "score_mode": score_mode,
            "total_return": res["total_return"],
            "annualized_return": res["annualized_return"],
            "max_drawdown": res["max_drawdown"],
            "sharpe": res["sharpe"],
            "median_3m": res["median_3m"],
            "avg_exposure": res["avg_exposure"],
            "avg_cash_pct": res["avg_cash_pct"],
            "avg_positions": res["avg_positions"],
            "cost_drag": res["cost_drag"],
            "trades_count": res["trades_count"],
            "buys_count": res["buys_count"],
            "stop_exits": res["stop_exits"],
            "target_exits": res["target_exits"],
            "time_exits": res["time_exits"],
            "win_rate": res["win_rate"],
            "avg_holding_days": res["avg_holding_days"],
            "open_positions_end": res["open_positions_end"],
        }
        results.append(row)
        print(
            f"  return={row['total_return']:.2%} mdd={row['max_drawdown']:.2%} "
            f"sharpe={row['sharpe']:.2f} avg_pos={row['avg_positions']:.1f} "
            f"exposure={row['avg_exposure']:.2%} cost={row['cost_drag']:.2%} "
            f"trades={row['trades_count']} win={row['win_rate']:.1%}",
            flush=True,
        )

    for mode in ["breakout", "pullback", "combined"]:
        signals = build_entry_signals(indicators, base, mode)
        for exit_name, params in [("default", default_params), ("wide", wide_params)]:
            name = f"swing_{mode}_{exit_name}"
            run_variant(name, mode, signals, score_map["mom63"], params, exit_name)

    very_wide_params = {
        **default_params,
        "initial_stop_atr_mult": 3.0,
        "trail_atr_mult": 4.0,
        "take_profit_r": 4.0,
        "max_hold_days": 60,
        "cooldown_days": 10,
    }
    tuned_variants = [
        ("tuned_breakout_wide_d1", "breakout", {}, {**wide_params, "max_new_per_day": 1, "cooldown_days": 10}, "mom63"),
        ("tuned_breakout_wide_d2", "breakout", {}, {**wide_params, "max_new_per_day": 2, "cooldown_days": 10}, "mom63"),
        ("tuned_breakout_vwide_d1_m126", "breakout", {}, {**very_wide_params, "max_new_per_day": 1}, "mom126"),
        (
            "tuned_breakout_50h_vol2_d1_m126",
            "breakout",
            {"breakout_lookback": 50, "volume_multiple": 2.0, "min_adv_toman": 1_000_000_000},
            {**very_wide_params, "max_new_per_day": 1},
            "mom126",
        ),
        (
            "tuned_breakout_50h_vol2_d2_m126",
            "breakout",
            {"breakout_lookback": 50, "volume_multiple": 2.0, "min_adv_toman": 1_000_000_000},
            {**very_wide_params, "max_new_per_day": 2},
            "mom126",
        ),
        (
            "tuned_combined_50h_vol2_d1_m126",
            "combined",
            {"breakout_lookback": 50, "volume_multiple": 2.0, "min_adv_toman": 1_000_000_000},
            {**very_wide_params, "max_new_per_day": 1},
            "mom126",
        ),
    ]
    for name, mode, sig_kwargs, params, score_mode in tuned_variants:
        signals = build_entry_signals(indicators, base, mode, **sig_kwargs)
        run_variant(name, mode, signals, score_map[score_mode], params, "tuned", signal_params=sig_kwargs, score_mode=score_mode)

    # Combine the best swing sleeve with the ETF core for a 50/50 portfolio view.
    core_path = base.resolve_path("data/results/etf_benchmark_equity.csv")
    combined_rows: list[dict[str, Any]] = []
    if core_path.exists():
        core_df = pd.read_csv(core_path, index_col=0, parse_dates=True)
        core_name = "proposed_caps_static_50FI_25G_25E"
        if core_name in core_df.columns:
            core = core_df[core_name].dropna()
            for name, eq in equity_map.items():
                common = core.index.intersection(eq.index)
                if len(common) < 2:
                    continue
                c = core.loc[common]
                s = eq.loc[common]
                c = c / c.iloc[0]
                s = s / s.iloc[0]
                rc = c.pct_change().fillna(0.0)
                rs = s.pct_change().fillna(0.0)
                combo = (1.0 + 0.5 * rc + 0.5 * rs).cumprod()
                total = float(combo.iloc[-1] - 1.0)
                years = len(combo) / 252.0
                ann = float((1.0 + total) ** (1.0 / years) - 1.0) if years > 0 else 0.0
                combined_rows.append(
                    {
                        "variant": f"50ETF_{name}",
                        "total_return": total,
                        "annualized_return": ann,
                        "max_drawdown": max_drawdown(pd.Series([1.0] + combo.tolist())),
                        "sharpe": sharpe_ratio(combo.pct_change()),
                        "median_3m": float(combo.pct_change(63).dropna().median()) if len(combo) > 63 else 0.0,
                    }
                )
    results.extend(combined_rows)

    out_dir = base.resolve_path("data/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "oos_start": str(start.date()),
        "oos_end": str(end.date()),
        "stock_symbols": len(symbols),
        "results": results,
    }
    (out_dir / "swing_research.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(equity_map).to_csv(out_dir / "swing_equity.csv", index_label="date", encoding="utf-8-sig")

    # Live value screen from the current snapshot. This is live-only because historical fundamentals are unavailable.
    snapshot_path = base.resolve_path("data/panels/all_symbols.csv")
    if snapshot_path.exists():
        snapshot = pd.read_csv(snapshot_path)
        value_candidates = current_value_screen(snapshot, base, indicators=indicators)
        value_candidates.to_csv(out_dir / "value_candidates.csv", index=False, encoding="utf-8-sig")
        print(f"\nCurrent value candidates: {len(value_candidates)}")
        if not value_candidates.empty:
            cols = [
                c
                for c in [
                    "symbol",
                    "name",
                    "sector",
                    "pe",
                    "sector_median_pe",
                    "relative_pe",
                    "tech_mom126",
                    "tech_vol60",
                    "quality_score",
                    "combined_score",
                    "eps_rial",
                    "mcap_rial",
                ]
                if c in value_candidates.columns
            ]
            print(value_candidates[cols].head(20).to_string(index=False))

    print("\n=== Swing results ===")
    display = pd.DataFrame([r for r in results if "variant" in r]).copy()
    cols = [c for c in ["variant", "total_return", "max_drawdown", "sharpe", "median_3m", "avg_exposure", "avg_positions", "cost_drag", "trades_count", "win_rate", "avg_holding_days"] if c in display.columns]
    display = display[cols]
    for col in ["total_return", "max_drawdown", "median_3m", "avg_exposure", "cost_drag", "win_rate"]:
        if col in display.columns:
            display[col] = display[col].map(lambda x: f"{x:.2%}")
    if "sharpe" in display.columns:
        display["sharpe"] = display["sharpe"].map(lambda x: f"{x:.2f}")
    print(display.to_string(index=False))
    print(f"\nSaved: {out_dir / 'swing_research.json'}")
    print(f"Saved: {out_dir / 'swing_equity.csv'}")
    if snapshot_path.exists():
        print(f"Saved: {out_dir / 'value_candidates.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

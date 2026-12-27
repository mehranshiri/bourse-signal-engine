from __future__ import annotations

from typing import Iterable

import pandas as pd

from .config import Settings
from .utils import normalize_symbol

GOLD_KEYWORDS = ["طلا", "سکه", "زر", "عیار", "مثقال", "شمش"]
FIXED_INCOME_KEYWORDS = ["درآمد ثابت", "سپرده", "اوراق", "اجاره", "اعتماد", "آرام", "گنج"]
INDEX_KEYWORDS = ["شاخص", "هم وزن", "هموزن", "سهامی", "بورس", "بازار", "سهمی"]
LEVERAGED_KEYWORDS = ["اهرمی", "اهرم", "دوایکس", "لوریج", "2 برابر", "دو برابر", "leveraged"]


def classify_etf(row: dict) -> str:
    text = f"{row.get('symbol', '')} {row.get('name', '')} {row.get('sector', '')}"
    # The strategy forbids leverage, so leveraged funds are never buyable.
    if any(k in text for k in LEVERAGED_KEYWORDS):
        return "leveraged"
    if any(k in text for k in GOLD_KEYWORDS):
        return "gold"
    if any(k in text for k in FIXED_INCOME_KEYWORDS):
        return "fixed_income"
    if any(k in text for k in INDEX_KEYWORDS):
        return "equity_index"
    return "other"


def select_universe(
    all_symbols: pd.DataFrame,
    config: Settings,
    holdings_symbols: Iterable[str] = (),
) -> pd.DataFrame:
    """Build the tradeable universe from BrsApi all-symbols snapshot.

    Selection is based on market cap and traded value, not nominal price. Current holdings
    are always included so the system can evaluate exits/stops for them too.
    """
    if all_symbols is None or all_symbols.empty:
        return pd.DataFrame()

    df = all_symbols.copy()
    df["symbol"] = df["symbol"].map(normalize_symbol)
    df = df[df["symbol"].astype(str).str.len() > 0]
    if "trade_value_rial" in df.columns:
        df = df.sort_values("trade_value_rial", ascending=False, na_position="last")
    df = df.drop_duplicates(subset=["symbol"], keep="first").reset_index(drop=True)

    name_col = df["name"].fillna("") if "name" in df.columns else pd.Series([""] * len(df))
    sector_col = df["sector"].fillna("") if "sector" in df.columns else pd.Series([""] * len(df))
    is_fund = (
        name_col.astype(str).str.contains("صندوق")
        | sector_col.astype(str).str.contains("صندوق")
        | sector_col.astype(str).str.contains("قابل معامله")
    )
    df["is_etf"] = is_fund
    df["etf_category"] = ""
    if df["is_etf"].any():
        df.loc[df["is_etf"], "etf_category"] = df[df["is_etf"]].apply(
            lambda r: classify_etf(r.to_dict()), axis=1
        )

    mcap = pd.to_numeric(df.get("mcap_rial"), errors="coerce")
    trade_value = pd.to_numeric(df.get("trade_value_rial"), errors="coerce")
    rial_per_toman = config.capital.rial_per_toman
    min_adv_rial = config.universe.min_adv_toman * rial_per_toman
    exclude_pct = config.universe.exclude_bottom_mcap_pct
    max_symbols = config.universe.max_universe_symbols

    stock_mask = (~df["is_etf"]) & mcap.notna() & (mcap > 0)
    mcap_threshold = None
    if stock_mask.any() and 0 < exclude_pct < 1:
        mcap_threshold = mcap[stock_mask].quantile(exclude_pct)
    eligible_stock = stock_mask & (mcap >= (mcap_threshold or 0)) & (trade_value.fillna(0) >= min_adv_rial)
    eligible_stock_symbols = set(df.loc[eligible_stock, "symbol"])

    selected: list[dict] = []
    holdings_norm = {normalize_symbol(s) for s in holdings_symbols}

    stock_candidates = df[stock_mask].copy()
    stock_candidates["_eligible"] = stock_candidates["symbol"].isin(eligible_stock_symbols)
    stock_candidates["_holding"] = stock_candidates["symbol"].isin(holdings_norm)
    stock_candidates = stock_candidates.sort_values(
        ["_eligible", "_holding", "trade_value_rial", "mcap_rial"],
        ascending=[False, False, False, False],
        na_position="last",
    )

    etf_budget = 0
    if config.universe.include_etfs:
        per_cat = config.universe.etf_max_per_category
        etfs = df[df["is_etf"] & df["etf_category"].isin(["gold", "fixed_income", "equity_index"])].copy()
        etfs = etfs.sort_values("trade_value_rial", ascending=False, na_position="last")
        for category in ["equity_index", "gold", "fixed_income"]:
            cat_df = etfs[etfs["etf_category"] == category].head(per_cat)
            for _, row in cat_df.iterrows():
                rec = row.to_dict()
                rec["selection_reason"] = f"etf:{category}"
                selected.append(rec)
        etf_budget = len(selected)

    slots = max(1, max_symbols - etf_budget)
    stock_rows = stock_candidates.head(slots)
    for _, row in stock_rows.iterrows():
        rec = row.to_dict()
        rec["selection_reason"] = "holding" if rec.get("_holding") else "liquid_stock"
        selected.append(rec)

    # Always include every current holding, even if it missed the liquidity/mcap filters.
    selected_symbols = {r["symbol"] for r in selected}
    for symbol in holdings_norm:
        if symbol and symbol not in selected_symbols:
            rows = df[df["symbol"] == symbol]
            if not rows.empty:
                rec = rows.iloc[0].to_dict()
                rec["selection_reason"] = "holding_forced"
                selected.append(rec)
                selected_symbols.add(symbol)

    out = pd.DataFrame(selected)
    if out.empty:
        return out
    out["is_holding"] = out["symbol"].isin(holdings_norm)
    out["eligible_for_buy"] = (
        ((~out["is_etf"]) & out["symbol"].isin(eligible_stock_symbols))
        | (out["is_etf"] & out["etf_category"].isin(["gold", "fixed_income", "equity_index"]))
    )
    return out.drop(columns=[c for c in ["_eligible", "_holding"] if c in out.columns]).reset_index(drop=True)

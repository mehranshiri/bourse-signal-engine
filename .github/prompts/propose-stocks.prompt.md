---
description: "Propose ideal stocks for the current market situation using the latest trade system outputs and write the report to reports/stock_proposals_<date>.md."
name: "Propose Ideal Stocks"
argument-hint: "Optional: as-of date, number of picks, fresh cash in toman"
agent: "agent"
---

# Propose Ideal Stocks

Using the freshest data available, propose the ideal stocks to hold or buy for the current market situation. Refresh the market data first (section 0), then read the data, reason about the market state, and write concrete, risk-aware proposals into a Markdown report file. Do not edit code and do not modify data files. The only file you write is the report described in section 5; the only data change allowed is the refresh in section 0.

## 0. Refresh market data before anything else

Never assume the cache holds today's session. Cached files are only as fresh as the last scheduled run (18:00 Tehran), so start every run by pulling the latest session.

- Run `python -m trade_system fetch --force` (or `scripts/daily_run.sh` when signals and report outputs should be regenerated too). This refreshes `market_overview.json`, `market_watch.json`, the daily session tables, the universe snapshot and the daily panels.
- Skip this step only when the user passed an explicit as-of date or explicitly asked to reuse the cache; say that you skipped it.
- If the fetch fails (network or TSETMC error), say so at the top of the report and fall back to the newest cached data.
- If the snapshot covers a session newer than the newest daily closing table, use the snapshot for prices, breadth, queues and trade value, and state clearly that technical indicators (ATR, RSI, SMA, momentum, 60 session high) lag by that many sessions.

## 1. Load the latest data

Use the most recent report date available. If the user passed an as-of date, use that date instead.

- Latest signal and decision data:
  - `reports/signals_<date>.json` (fields: `market_regime`, `risk`, `protection_active`, `decision`, `deployment_plan`, `orders`, `holdings`, `top_scores`, `portfolio`)
  - `reports/top_scores_<date>.csv`
  - `reports/holdings_<date>.csv` (weights, stop levels, ATR, PnL)
  - `reports/orders_<date>.csv`
- Portfolio and state:
  - `data/state/live_state.json`
  - `data/portfolio_snapshot.csv`
  - `data/state/equity_history.csv`
- Market situation:
  - `config/settings.json` (risk limits, regime caps, deployment tranches)
  - `data/results/etf_benchmark.json` and `data/results/diagnostics.json` (context on what has actually worked)
  - `data/results/swing_research.json` and `data/results/value_candidates.csv` (trend, momentum, volume, PE and quality factors)
  - `data/cache/tsetmc/indices/32097828799138957.json` (TEDPIX) and `67130298613737946.json` (equal-weight index): compare the last close with its 20 and 60 day averages to judge index trend and breadth
  - `data/panels/universe.csv`, `close.csv`, `turnover.csv` if you need recent liquidity and price trends per symbol

If a file for the latest date is missing, say so explicitly and fall back to the most recent available date. Never invent prices, scores, or fundamentals.

## 2. Assess the market situation first

Before proposing anything, write a short "Market Situation" section covering:

1. **Regime**: benchmark trend (TEDPIX and equal-weight index vs 20/60 day averages) and the resulting `equity_cap` from `market_regime`.
2. **Breadth**: share of the universe above its 200 day average or with positive 126 day momentum, if computable from the panels.
3. **Risk state**: portfolio drawdown, `halt_new_buys`, `reduce_risk`, `hard_stop`, `protection_active`.
4. **Deployment**: current tranche status from `deployment_plan` and `live_state.json`, and how much cash is actually available.
5. **System decision**: what the trading system decided (buys, sells, holds, no-op) and whether these proposals agree with it. If the system says no orders, explain why and label proposals as watchlist rather than buy.

## 3. Constraints (hard rules)

- No leveraged funds: exclude `اهرم`, `دوایکس`, `بیدار` and any other fund classified as leveraged.
- Max weight per symbol: `risk.max_position_pct` (default 20%).
- Max weight per sector: `risk.max_sector_pct` (default 35%).
- Max positions: `risk.max_positions` (default 10).
- Respect the current equity cap from `market_regime`; total equity exposure across existing holdings and new proposals must not exceed it.
- If `risk.halt_new_buys` is true, or `protection_active` is true, propose no buys; list candidates only with a note on what must change before buying.
- Suggested amounts are in Toman. Do not suggest more cash than the portfolio actually has.
- Positions must respect existing holdings: avoid duplicate names, and flag any proposal that would break a sector cap after combining with current holdings.

## 4. Pick the ideal stocks

Rank candidates by combining:

- System score from `top_scores_<date>.csv` and `value_candidates.csv` (`combined_score`, `value_score`, `quality_score`).
- Trend and momentum: close above SMA200, positive 126 day momentum, liquidity from `turnover` / `trade_value_rial`.
- Valuation: PE relative to sector median (`relative_pe`) where available.
- Risk: distance to stop, ATR as a share of price, recent drawdown, volume confirmation.
- Current market context: favor lower beta, higher liquidity names when the regime cap is reduced; favor leaders when the cap is full.

Prefer 3 to 5 proposals unless the user asked for a different count. Quality over quantity: if nothing looks worth buying, say so and propose holding cash or the ETF core instead.

## 5. Write the report to a Markdown file

Save the full report to `reports/stock_proposals_<as-of-date>.md`, where `<as-of-date>` is the report date in `YYYY-MM-DD` form (for example `reports/stock_proposals_2026-12-24.md`). For a post-close or intraday run that date is the session date of the freshest snapshot (normally today), not the date of the last `signals_*.json`. Create the `reports/` folder if it does not exist. If the file already exists for the same date, replace it with the new run and note the generation time in the file header.

The file starts with a title and a metadata line: as-of date, generation time, and a one line note on data freshness.

Write the entire report in Persian (Farsi), including headings, labels, and notes. Keep symbol and sector names exactly as they appear in the data. Keep numbers, percentages, and Toman amounts as digits (for example 3,054 and 12.0%). Use this exact structure with the Persian headings below:

### وضعیت بازار
Short bullets for regime, breadth, risk state, deployment, and system decision. Include the as-of date and the data files used.

### سهام پیشنهادی
A table with these columns:

| نماد | نام | صنعت | قیمت آخر (تومان) | امتیاز | ناحیه ورود (تومان) | حد ضرر اولیه (تومان) | هدف (تومان) | وزن پیشنهادی | مبلغ پیشنهادی (تومان) | دلیل |
|---|---|---|---|---|---|---|---|---|---|---|

"ناحیه ورود" and "حد ضرر اولیه" should be derived from recent price data (for example recent support and ATR from `holdings` or panels), and must include the basis for the numbers. "دلیل" is one or two sentences tying the pick to the market situation and the factor scores.

### دارایی‌های فعلی
For each current holding, state: نگه‌داشتن، کاهش، یا خروج, with stop level and reason. If the system emitted orders, restate them and note whether you agree.

### ریسک‌ها و چه چیزی دیدگاه را تغییر می‌دهد
List the main risks (regime shift, sector concentration, stop breaches, liquidity, data staleness) and the conditions under which the proposals should be reconsidered.

### داده‌های استفاده‌شده
List every file read with its date or last modified time so the user can judge freshness.

After writing the file, reply in chat in Persian with the file path and a short summary: the market situation in two or three lines, the proposed symbols with weights, and any warnings. Do not paste the full report into chat unless the user asks.

## 6. Behavior on repeated runs

Every run must recompute from the latest data and write a fresh report file. Do not reuse a previous run's picks unless they still pass the checks above. Read the previous day's `reports/stock_proposals_*.md` only to note changes in picks or stance. If the newest snapshot and the newest daily panels are older than the latest trading session that should have closed, say so at the top of the file in Persian and mark the affected numbers as «داده کهنه».

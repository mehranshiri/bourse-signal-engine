# Trade system

Iranian stock market decision-support system: selects a tracked universe from Tehran exchange data, scores it, validates a strategy through walk-forward backtesting against a gate, and produces a daily order sheet for manual entry at the broker.

## Market

**Session**:
A Tehran exchange trading day (Saturday to Wednesday).

**Universe**:
The symbols the system tracks: buyable stocks, selected ETFs per category, and current **Holdings**.

**Buyable**:
A **Universe** member's static flag that the strategy permits buying (leveraged funds are never buyable).
_Avoid_: eligible (for the static flag)

**Eligible**:
A **Universe** member on a given **Session** that has enough history and traded value to be a **Target portfolio** candidate; unlike **Buyable**, it is rolling.
_Avoid_: buyable (for the rolling check)

**Snapshot**:
One row per instrument for the latest completed **Session**.

**Panel**:
A date-by-symbol table of one market field (close, open, high, low, volume, turnover).

**ETF category**:
Classification of a fund as gold, fixed_income, equity_index or leveraged; leveraged funds are never **Buyable**.

**Benchmark**:
The market reference series; TEDPIX is primary and the equal-weight **Universe** series is secondary.

**Regime cap**:
The maximum equity exposure allowed by the **Benchmark** trend: 1.0, 0.7 or 0.5.

**Equity cap**:
The minimum of the **Regime cap** and one minus the minimum cash share.

## Strategy

**Factor score**:
A symbol's blended rank across the momentum, trend, vol_mom, liquidity and low_vol factors.

**Factor weights**:
The weights of the factors inside a composite **Factor score**.
_Avoid_: weights

**Target portfolio**:
The desired holdings for a **Decision session**: up to the maximum number of positions, equally weighted, within position, sector and **Equity cap** limits.

**Target weights**:
Each symbol's share in the **Target portfolio**.
_Avoid_: weights

**Hold buffer**:
Incumbents ranked within the maximum positions plus the buffer keep their **Target portfolio** slot even if new candidates rank above them.

**Decision session**:
The **Session** on which a new **Target portfolio** is set: every N decision weekdays present in the market calendar.

**Holdings**:
What the broker account actually holds, plus cash.
_Avoid_: portfolio (alone)

## Risk

**Equity**:
**Holdings** value plus cash.

**Peak equity**:
The highest **Equity** recorded since the **Live state** started.

**Drawdown**:
One minus **Equity** over **Peak equity**.

**Trailing stop**:
Exit level at the maximum of a fixed percentage below the recent high and one ATR multiple below that high.

**Halt new buys**, **Reduce risk**, **Hard stop**:
**Drawdown** thresholds that block buys, trim all positions to a target exposure, or liquidate.

**Protection window**:
The opening period of **Live state** during which **Holdings** are preserved and only **Mandatory sells** are issued.

**Mandatory sell**:
A sell forced by risk rather than by **Target weights**: a **Trailing stop** hit, **Hard stop**, **Reduce risk** trim or **Liquidation window** sell.

**Risk policy**:
The single owner of the system's risk rules: **Trailing stop** levels, **Drawdown** thresholds, **Regime cap**, cap trims and trading costs.

**Live state**:
The persisted state of the live strategy: **Protection window**, **Peak equity**, last **Decision session**, tranche progress and equity history.

## Execution

**Order**:
A proposed trade for manual entry, with side, quantity, price limits, **Trailing stop** level and reason.

**Reason**:
The canonical label on an **Order** or simulated trade naming the rule that caused it.

**Tranche**:
A fraction of investable cash deployed on a **Decision session**, spaced by a fixed number of **Sessions**.

**Deadline**:
The Jalali repayment date.

**Liquidation window**:
The period before the **Deadline** in which the system raises the repayment amount through **Mandatory sells**.

## Validation

**Walk-forward window**:
A train period that selects **Factor weights** and a following test period evaluated out of sample.

**Gate**:
The pass/fail checks on the out-of-sample result: positive return, beats the **Cash benchmark**, maximum **Drawdown** limit, hit rate, median three-month return, and stability in the last three **Walk-forward windows**.

**Pick**:
One holding period of a symbol, used to compute hit rate.
_Avoid_: trade

**Cash benchmark**:
The risk-free alternative return (20% annualised) the strategy must beat.

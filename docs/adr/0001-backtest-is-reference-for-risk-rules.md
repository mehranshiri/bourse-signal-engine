# Backtest is the reference for risk rules

The walk-forward simulator and live signals both enforce risk rules and had drifted apart. We decided one **Risk policy** module, built from typed settings, serves both, and where the two paths differed the simulation semantics win because the **Gate** and all research numbers measure that path. Live therefore adopts simulation behaviour: position and sector cap trims happen only at **Decision sessions** (through **Target weights**), while **Trailing stop**, **Hard stop** and **Reduce risk** stay daily, and rebalance cadence counts **Sessions** from the market panel instead of calendar days.

## Considered Options

- Live semantics as the reference: rejected because the **Gate** and every research result would no longer describe what is measured.
- Per-rule arbitration: rejected because it keeps two owners for one rule set and invites the same drift back.

## Consequences

- The live path no longer trims positions that drift above caps between **Decision sessions**.
- Changing a risk rule means changing the shared **Risk policy**, then re-running the backtest and the **Gate**.

# bourse-signal-engine

Decision-support system for the Tehran Stock Exchange. It selects a tracked universe from TSETMC market data, scores symbols with a factor model, validates the strategy with walk-forward backtesting against a risk gate, and produces a daily order sheet for manual entry at the broker.

This is a personal research tool, not investment advice. It does not place orders.

## What it does

- **Universe and data**: pulls snapshots, daily candles, and index series from TSETMC (or BrsApi when configured), with local file caches and adjusted prices.
- **Scoring**: ranks stocks and ETFs on momentum, trend, volatility momentum, liquidity, and low volatility factors.
- **Target portfolio**: proposes an equal-weight portfolio inside position, sector, and market-regime exposure caps.
- **Backtesting**: walk-forward evaluation with realistic costs, trailing stops, drawdown rules, and a pass/fail gate.
- **Daily signals**: writes reports, order sheets, holdings, and a dashboard from the latest completed session.
- **Ledger**: records executed trades, dated Holdings snapshots, cash flows, and performance history in a local SQLite database; stores no proposed Orders or market data.
- **Research scripts**: ETF blend benchmark and swing/value strategy experiments under `scripts/`.

See `GLOSSARY.md` for the domain vocabulary and `docs/adr/` for design decisions.

## Requirements

- Python 3.11+
- Dependencies in `requirements.txt`

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
cp config/settings.example.json config/settings.json
```

Then edit `config/settings.json` with your own capital, deadline, and portfolio file. `config/settings.json` and any broker export are ignored by git and must not be committed.

Optional environment variables (`.env`):

- `BRSAPI_KEY`: API key for the BrsApi provider.
- `IRAN_PROXY_URL`: HTTP(S) proxy for TSETMC access from outside Iran.

## Usage

Run the CLI as a module:

```bash
python -m trade_system doctor     # check environment and API connectivity
python -m trade_system portfolio  # parse broker portfolio export and capture a Holdings snapshot
python -m trade_system fetch      # refresh snapshot, universe, and daily candles
python -m trade_system backtest   # walk-forward backtest and gate evaluation
python -m trade_system signals    # daily signals, order sheet, and reports
python -m trade_system run        # fetch, backtest, and signals in one go (captures a snapshot)

python -m trade_system ledger record   # record an executed trade (prompts for missing values)
python -m trade_system ledger cash     # record a deposit, withdrawal, or repayment
python -m trade_system ledger history  # Equity snapshots, TWR vs Benchmark, and trade outcomes
python -m trade_system ledger backfill # import existing dated Holdings reports as backfilled snapshots
python -m trade_system ledger backup   # write a local backup and keep the last 30
```

`portfolio` and `run` accept `--as-of YYYY-MM-DD`; for `portfolio` it sets the snapshot date. `ledger history --json` prints machine-readable output. Money is stored as integer Rial and displayed in Toman.

Tests use the standard library runner:

```bash
python -m unittest discover -s tests
```

Daily automation lives in `scripts/daily_run.sh` and `scripts/com.trade.daily.plist` (macOS launchd, Saturday to Wednesday at 18:00 local). The daily runner runs the ledger backup only after a successful `run`.

## Project layout

```
trade_system/   core package: providers, factors, target portfolio, backtest, signals, reports
scripts/        daily runner, diagnostics, ETF benchmark, swing research
tests/          unit tests and TSETMC fixtures
config/         example settings
docs/           ADRs
GLOSSARY.md     domain terminology
```

## Privacy

Generated data, reports, cached market files, broker exports, local settings, the ledger database (`data/ledger.db`), local backups (`data/backups/`), and the personal dashboard (`index.html`) are excluded from version control. Keep it that way before pushing to a public remote.

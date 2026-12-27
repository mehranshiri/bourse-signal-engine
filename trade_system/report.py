from __future__ import annotations

import datetime as dt
import html
import json
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from .config import Settings
from .utils import ensure_dir, format_pct, format_toman, to_persian_digits


def _json_default(value: Any) -> Any:
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:  # noqa: BLE001
            return str(value)
    return str(value)


def save_reports(
    config: Settings,
    signal_result: dict[str, Any],
    backtest_result: dict[str, Any] | None = None,
) -> dict[str, Path]:
    reports_dir = ensure_dir(config.resolve_path("reports"))
    date_tag = signal_result.get("as_of", dt.date.today().isoformat())
    paths: dict[str, Path] = {}

    json_path = reports_dir / f"signals_{date_tag}.json"
    json_path.write_text(
        json.dumps({"signals": signal_result, "backtest": backtest_result}, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    paths["signals_json"] = json_path

    orders = pd.DataFrame(signal_result.get("orders", []))
    orders_path = reports_dir / f"orders_{date_tag}.csv"
    orders.to_csv(orders_path, index=False, encoding="utf-8-sig")
    paths["orders_csv"] = orders_path

    holdings = pd.DataFrame(signal_result.get("holdings", []))
    holdings_path = reports_dir / f"holdings_{date_tag}.csv"
    holdings.to_csv(holdings_path, index=False, encoding="utf-8-sig")
    paths["holdings_csv"] = holdings_path

    top_scores = pd.DataFrame(signal_result.get("top_scores", []))
    top_path = reports_dir / f"top_scores_{date_tag}.csv"
    top_scores.to_csv(top_path, index=False, encoding="utf-8-sig")
    paths["top_scores_csv"] = top_path

    html_text = render_dashboard_html(signal_result, backtest_result)
    html_path = reports_dir / f"daily_{date_tag}.html"
    html_path.write_text(html_text, encoding="utf-8")
    paths["daily_html"] = html_path
    index_path = config.resolve_path("index.html")
    index_path.write_text(html_text, encoding="utf-8")
    paths["index_html"] = index_path
    return paths


def _table(headers: list[str], rows: list[list[Any]], table_id: str = "") -> str:
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(c if c is not None else '-'))}</td>" for c in row)
        body_rows.append(f"<tr>{cells}</tr>")
    id_attr = f' id="{html.escape(table_id)}"' if table_id else ""
    return f'<div class="table-wrap"><table{id_attr}><thead><tr>{head}</tr></thead><tbody>{"".join(body_rows)}</tbody></table></div>'


def render_dashboard_html(
    signal_result: dict[str, Any],
    backtest_result: dict[str, Any] | None = None,
) -> str:
    portfolio = signal_result.get("portfolio", {})
    deadline = signal_result.get("deadline", {})
    risk = signal_result.get("risk", {})
    regime = signal_result.get("market_regime", {})

    total_equity = portfolio.get("total_equity_toman", 0.0)
    stocks_value = portfolio.get("stocks_value_toman", 0.0)
    cash = portfolio.get("cash_toman", 0.0)
    drawdown = portfolio.get("drawdown", 0.0)

    cards = [
        ("کل دارایی (تومان)", format_toman(total_equity)),
        ("ارزش سهام (تومان)", format_toman(stocks_value)),
        ("نقد (تومان)", format_toman(cash)),
        ("افت از سقف", f"{drawdown * 100:.2f}%"),
        ("سقف سهم در رژیم بازار", f"{regime.get('equity_cap', 0) * 100:.0f}%"),
        ("روز تا سررسید", str(deadline.get("days_to_deadline", "-"))),
    ]
    cards_html = "".join(
        f'<div class="card"><div class="card-label">{html.escape(label)}</div><div class="card-value">{html.escape(str(value))}</div></div>'
        for label, value in cards
    )

    # Backtest gate
    gate_html = ""
    if backtest_result:
        gate = backtest_result.get("gate", {})
        status = "قبول: عبور از دروازه" if gate.get("passed") else "رد: عدم عبور از دروازه (ورود نکنید)"
        badge_class = "ok" if gate.get("passed") else "bad"
        checks = gate.get("checks", {})
        check_names = {
            "positive_return": "بازده مثبت",
            "beats_cash_benchmark": "بهتر از بازده نقد/بدون ریسک",
            "drawdown_within_limit": "حداکثر افت کمتر از ۱۵٪",
            "hit_rate_ok": "نرخ برد پوزیشن‌ها حداقل آستانه",
            "median_3m_ok": "میانه بازده ۳ ماهه مثبت",
            "stability_last3_ok": "مثبت در ۲ از ۳ پنجره آخر",
        }
        checks_rows = [
            [check_names.get(k, k), "قبول" if v else "رد"]
            for k, v in checks.items()
        ]
        metrics_rows = [
            ["بازده کل out-of-sample", format_pct(gate.get("total_return"))],
            ["بازده TEDPIX (مرجع)", format_pct(gate.get("benchmark_return"))],
            ["بازده نقد/بدون ریسک", format_pct(gate.get("cash_benchmark_return"))],
            ["بازده مازاد مقابل TEDPIX", format_pct(gate.get("excess_return"))],
            ["بازده مازاد مقابل نقد", format_pct(gate.get("excess_vs_cash"))],
            ["بازده سالانه", format_pct(gate.get("annualized_return"))],
            ["نوسان سالانه", format_pct(gate.get("volatility"))],
            ["شارپ", f"{gate.get('sharpe', 0):.2f}"],
            ["حداکثر افت سرمایه", format_pct(gate.get("max_drawdown"))],
            ["نرخ برد پوزیشن‌ها", format_pct(gate.get("hit_rate"))],
            ["حداقل نرخ برد", format_pct(gate.get("min_hit_rate"))],
            ["میانه بازده ۳ ماهه", format_pct(gate.get("rolling_3m_median"))],
            ["تعداد پوزیشن ثبت‌شده", str(gate.get("picks_count", 0))],
        ]
        windows_rows = []
        for w in backtest_result.get("windows", []):
            weights = w.get("chosen_weights", {})
            weights_text = "، ".join(f"{k}:{v:.2f}" for k, v in weights.items())
            windows_rows.append(
                [
                    w.get("test_start", ""),
                    w.get("test_end", ""),
                    format_pct(w.get("return")),
                    format_pct(w.get("benchmark_return")),
                    format_pct(w.get("max_drawdown")),
                    "بله" if w.get("stopped") else "خیر",
                    weights_text,
                ]
            )
        windows_table = _table(
            ["شروع تست", "پایان تست", "بازده", "شاخص", "حداکثر افت", "توقف اضطراری", "وزن‌های انتخاب‌شده"],
            windows_rows,
            "windows-table",
        )
        gate_html = f"""
        <section class="panel">
          <h2>وضعیت دروازه بکتست <span class="badge {badge_class}">{html.escape(status)}</span></h2>
          <div class="grid-2">
            <div>{_table(["معیار", "نتیجه"], checks_rows, "gate-checks")}</div>
            <div>{_table(["شاخص عملکرد", "مقدار"], metrics_rows, "gate-metrics")}</div>
          </div>
          <h3>پنجره‌های walk-forward</h3>
          {windows_table}
        </section>
        """

    orders = signal_result.get("orders", [])
    order_rows = []
    for o in orders:
        order_rows.append(
            [
                o.get("symbol"),
                o.get("name"),
                o.get("action"),
                o.get("priority"),
                f"{float(o.get('quantity', 0)):.0f}",
                format_toman(o.get("price_ref_toman")),
                format_toman(o.get("price_min_toman")),
                format_toman(o.get("price_max_toman")),
                format_toman(o.get("stop_level_toman")),
                format_toman(o.get("estimated_value_toman")),
                format_toman(o.get("estimated_cost_toman")),
                o.get("reason"),
            ]
        )
    orders_table = _table(
        [
            "نماد",
            "نام",
            "نوع",
            "اولویت",
            "تعداد سهم",
            "قیمت مرجع (تومان)",
            "حداقل قیمت",
            "حداکثر قیمت",
            "حد ضرر",
            "ارزش تقریبی",
            "هزینه تقریبی",
            "دلیل",
        ],
        order_rows,
        "orders-table",
    )

    holdings = signal_result.get("holdings", [])
    holding_rows = []
    for h in holdings:
        holding_rows.append(
            [
                h.get("symbol"),
                h.get("name"),
                f"{float(h.get('quantity', 0)):.0f}",
                format_toman(h.get("price_toman")),
                format_toman(h.get("value_toman")),
                format_pct(h.get("weight")),
                format_toman(h.get("avg_buy_price_toman")),
                format_toman(h.get("stop_level_toman")),
                "فعال" if h.get("stop_hit") else "خیر",
                f"{float(h.get('score', 0)):.3f}" if h.get("score") is not None and pd.notna(h.get("score")) else "-",
            ]
        )
    holdings_table = _table(
        ["نماد", "نام", "تعداد", "قیمت (تومان)", "ارزش (تومان)", "وزن", "میانگین خرید", "حد ضرر", "حد ضرر فعال", "امتیاز"],
        holding_rows,
        "holdings-table",
    )

    top_rows = [[t.get("symbol"), f"{float(t.get('score', 0)):.4f}"] for t in signal_result.get("top_scores", [])]
    top_table = _table(["نماد", "امتیاز مدل"], top_rows, "top-scores-table")

    plan_rows = [
        ["تاریخ سررسید", f"{deadline.get('deadline_jalali', '-')} ({deadline.get('deadline_gregorian', '-')})"],
        ["مبلغ بازپرداخت (تومان)", format_toman(deadline.get("repay_toman"))],
        ["شروع کاهش ریسک", str(deadline.get("liquidation_start_date", "-"))],
        ["مهلت تکمیل فروش", str(deadline.get("liquidation_finish_date", "-"))],
        ["وضعیت فعلی", "حالت نقدشوندگی فعال" if deadline.get("liquidation_mode") else "عادی"],
        ["نقد لازم برای تأمین بازپرداخت", format_toman(deadline.get("need_to_raise_toman"))],
    ]
    deployment = signal_result.get("deployment_plan", {}) or {}
    if deployment.get("active"):
        plan_rows.append(
            ["تزریق سرمایه (قسط)", f"{deployment.get('tranche_index')} از {deployment.get('tranche_count')}"]
        )
        plan_rows.append(
            ["مبلغ قابل تزریق این مرحله (تومان)", format_toman(deployment.get("tranche_amount_toman"))]
        )
        if deployment.get("sessions_until_next"):
            plan_rows.append(["جلسات تا قسط بعدی", str(deployment.get("sessions_until_next"))])
    plan_table = _table(["مورد", "مقدار"], plan_rows, "deadline-table")
    sell_plan = deadline.get("sell_plan", [])
    sell_plan_table = ""
    if sell_plan:
        sell_plan_table = "<h3>برنامه فروش برای بازپرداخت</h3>" + _table(
            ["نماد", "تعداد", "قیمت (تومان)", "ارزش"],
            [
                [x.get("symbol"), f"{float(x.get('quantity', 0)):.0f}", format_toman(x.get("price_toman")), format_toman(x.get("value_toman"))]
                for x in sell_plan
            ],
            "repay-sell-table",
        )

    cleanup = signal_result.get("cleanup_candidates", [])
    cleanup_html = ""
    if cleanup:
        cleanup_html = "<h3>پیشنهاد اختیاری پاکسازی پوزیشن‌های کوچک و ضعیف</h3>" + _table(
            ["نماد", "وزن", "امتیاز", "دلیل"],
            [[c.get("symbol"), format_pct(c.get("weight")), f"{float(c.get('score', 0)):.3f}", c.get("reason")] for c in cleanup],
            "cleanup-table",
        )

    protection_text = "فعال (پرتفوی فعلی حفظ می‌شود مگر حد ضرر یا نقض سقف ریسک)" if signal_result.get("protection_active") else "غیرفعال"
    thresholds = signal_result.get("risk_thresholds", {}) or {}
    risk_rows = [
        ["افت فعلی از سقف", format_pct(drawdown)],
        ["توقف خرید جدید در افت", f"{float(thresholds.get('halt_new_buys', 0.0)) * 100:.0f}%"],
        ["کاهش ریسک در افت", f"{float(thresholds.get('reduce_risk', 0.0)) * 100:.0f}%"],
        ["توقف کامل در افت", f"{float(thresholds.get('hard_stop', 0.0)) * 100:.0f}%"],
        ["حفاظت از پرتفوی فعلی", protection_text],
        ["رژیم بازار (سقف سهام)", f"{float(regime.get('benchmark_regime_cap', 1.0)) * 100:.0f}%"],
        ["سقف تخصیص سهام (رژیم و کف نقد)", f"{float(regime.get('equity_cap', 1.0)) * 100:.0f}%"],
    ]
    risk_table = _table(["مورد", "مقدار"], risk_rows, "risk-table")

    as_of = html.escape(str(signal_result.get("as_of", "")))
    eval_date = html.escape(str(signal_result.get("evaluation_date", "")))
    weights = signal_result.get("weights", {})
    weights_text = html.escape("، ".join(f"{k}: {v:.2f}" for k, v in weights.items()))

    return f"""<!DOCTYPE html>
<html lang="fa" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>داشبورد سیستم معاملاتی بورس ایران</title>
<style>
  :root {{ --bg:#0f172a; --panel:#1e293b; --text:#e2e8f0; --muted:#94a3b8; --ok:#22c55e; --bad:#ef4444; --warn:#f59e0b; --border:#334155; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:24px; font-family: Tahoma, "Vazirmatn", sans-serif; background:var(--bg); color:var(--text); line-height:1.7; }}
  h1,h2,h3 {{ margin:0 0 12px; }}
  h1 {{ font-size:22px; }}
  h2 {{ font-size:18px; }}
  h3 {{ font-size:15px; margin-top:18px; color:#cbd5e1; }}
  .meta {{ color:var(--muted); font-size:13px; margin-bottom:18px; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin-bottom:18px; }}
  .card {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .card-label {{ color:var(--muted); font-size:12px; }}
  .card-value {{ font-size:19px; font-weight:700; margin-top:4px; }}
  .panel {{ background:var(--panel); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; }}
  .table-wrap {{ overflow-x:auto; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th,td {{ border:1px solid var(--border); padding:7px 9px; text-align:right; white-space:nowrap; }}
  th {{ background:#0b1220; color:#cbd5e1; }}
  .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:14px; }}
  .badge {{ display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; margin-right:8px; }}
  .badge.ok {{ background:rgba(34,197,94,.15); color:var(--ok); border:1px solid rgba(34,197,94,.5); }}
  .badge.bad {{ background:rgba(239,68,68,.15); color:var(--bad); border:1px solid rgba(239,68,68,.5); }}
  .footer {{ color:var(--muted); font-size:12px; margin-top:18px; }}
</style>
</head>
<body>
  <h1>سیستم تصمیم‌پشتیبان معاملات بورس ایران</h1>
  <div class="meta">تاریخ اجرا: {as_of} &nbsp;|&nbsp; آخرین داده بازار: {eval_date} &nbsp;|&nbsp; وزن‌های مدل: {weights_text}</div>
  <div class="cards">{cards_html}</div>
  {gate_html}
  <section class="panel">
    <h2>برگه سفارش</h2>
    <div class="meta">سفارش‌ها را به صورت دستی در کارگزاری مفید ثبت کنید. سفارش‌های اولویت پایین‌تر پس از تأیید نقد و قواعد ریسک.</div>
    {orders_table}
  </section>
  <section class="panel">
    <h2>وضعیت پرتفوی و حد ضرر</h2>
    {holdings_table}
    {cleanup_html}
  </section>
  <section class="panel">
    <h2>رژیم بازار و قواعد ریسک</h2>
    {risk_table}
  </section>
  <section class="panel">
    <h2>برنامه سررسید و بازپرداخت ۴۰۰ میلیون تومان</h2>
    {plan_table}
    {sell_plan_table}
  </section>
  <section class="panel">
    <h2>برترین امتیازهای مدل</h2>
    {top_table}
  </section>
  <div class="footer">
    این سیستم تصمیم‌پشتیبان است و سفارش‌ها را خودکار ثبت نمی‌کند. سود تضمین نمی‌شود؛ مسئولیت هر تصمیم معاملاتی با کاربر است.
  </div>
</body>
</html>
"""

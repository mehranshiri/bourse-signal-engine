from __future__ import annotations

import datetime as dt
import re
from pathlib import Path
from typing import Any

import jdatetime

PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_digits(text: Any) -> str:
    return str(text).translate(PERSIAN_DIGITS)


def normalize_symbol(symbol: Any) -> str:
    text = str(symbol or "").strip()
    text = text.replace("ي", "ی").replace("ك", "ک").replace("\u200c", "").replace(" ", "")
    return text


def jalali_to_gregorian(value: str | dt.date) -> dt.date:
    if isinstance(value, dt.date):
        return value
    text = normalize_digits(str(value).strip()).replace("-", "/")
    parts = [int(p) for p in text.split("/") if p]
    if len(parts) != 3:
        raise ValueError(f"Invalid Jalali date: {value}")
    jy, jm, jd = parts
    return jdatetime.date(jy, jm, jd).togregorian()


def gregorian_to_jalali(value: dt.date | dt.datetime) -> str:
    if isinstance(value, dt.datetime):
        value = value.date()
    jd = jdatetime.date.fromgregorian(date=value)
    return f"{jd.year:04d}/{jd.month:02d}/{jd.day:02d}"


def parse_jalali_datetime(value: str) -> dt.date:
    """Parse '1404-02-24' or '1404/02/24' (with optional time) into a Gregorian date."""
    text = normalize_digits(str(value)).strip()
    text = re.split(r"[ T]", text)[0]
    parts = re.split(r"[/-]", text)
    if len(parts) < 3:
        raise ValueError(f"Invalid Jalali date: {value}")
    jy, jm, jd = int(parts[0]), int(parts[1]), int(parts[2])
    return jdatetime.date(jy, jm, jd).togregorian()


def to_persian_digits(value: Any) -> str:
    return str(value).translate(str.maketrans("0123456789.", "۰۱۲۳۴۵۶۷۸۹٫"))


def format_toman(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{float(value):,.0f}"


def format_pct(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{float(value) * 100:+.2f}%"


def safe_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = normalize_digits(value).replace(",", "").strip()
        if cleaned in {"", "-", "None", "null"}:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_text(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")

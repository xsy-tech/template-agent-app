"""Number formatting shared by the answers, the charts, and the canvas."""

from __future__ import annotations


def money(value: float) -> str:
    """Format US dollars for Chinese readers."""
    sign = "-" if value < 0 else ""
    value = abs(value)
    if value >= 10_000:
        return f"{sign}{value / 10_000:,.2f} 万美元"
    return f"{sign}{value:,.0f} 美元"


def signed_money(value: float) -> str:
    return f"+{money(value)}" if value >= 0 else f"−{money(-value)}"


def pct(value: float, *, signed: bool = True) -> str:
    """A fraction as a percent with one decimal, such as +2.4% or −5.8%."""
    if not signed:
        return f"{abs(value):.1%}"
    return f"+{value:.1%}" if value >= 0 else f"−{-value:.1%}"

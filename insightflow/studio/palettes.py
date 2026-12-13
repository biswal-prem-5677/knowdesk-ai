"""Curated colour systems. Qualitative palettes for categories, sequential/diverging scales for magnitude, plus themes."""
from __future__ import annotations

PALETTES: dict[str, list[str]] = {
    "insightflow": ["#0B6E6E", "#E0A030", "#3B5B92", "#C2410C", "#6B8F71", "#7A5C99", "#B08968", "#4A5568"],
    "colorblind_safe": ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#56B4E9", "#CC79A7", "#F0E442", "#555555"],
    "editorial": ["#1F3A5F", "#C8553D", "#588157", "#F2A541", "#6D597A", "#2A9D8F", "#B56576", "#8D99AE"],
    "ocean": ["#03045E", "#0077B6", "#00B4D8", "#48CAE4", "#023E8A", "#0096C7", "#90E0EF", "#5C7CFA"],
    "sunset": ["#7F1D1D", "#C2410C", "#E0A030", "#F4A261", "#9A3412", "#B45309", "#78350F", "#E9C46A"],
    "forest": ["#14532D", "#3F7D58", "#84A98C", "#52796F", "#2F3E46", "#A3B18A", "#588157", "#CAD2C5"],
    "pastel": ["#8FBFBF", "#F2C879", "#9DB4D8", "#E5A38C", "#B5CBB7", "#C3B1D6", "#D9C2A6", "#B8C0CC"],
    "midnight": ["#5EEAD4", "#FBBF24", "#93C5FD", "#FB7185", "#A78BFA", "#86EFAC", "#FDBA74", "#CBD5E1"],
    "mono_teal": ["#064545", "#0B6E6E", "#2E8E88", "#5BAAA4", "#8CC5C0", "#B9DCD8", "#D8EDEB", "#EEF7F6"],
}
SEQUENTIAL: dict[str, list[str]] = {
    "teal": ["#F1F7F6", "#C9E4E1", "#8CC5C0", "#4FA39C", "#0B6E6E", "#064545"],
    "amber": ["#FFF8EB", "#FBE2B0", "#F4C26B", "#E0A030", "#B87514", "#7A4A08"],
    "blue": ["#F2F6FC", "#C9D8EF", "#93B0DC", "#5B86C4", "#3B5B92", "#1F3763"],
    "ember": ["#FFF5F0", "#FBD0B8", "#F29A72", "#D9642F", "#A63D12", "#5E1F08"],
    "dark_teal": ["#0F2A2E", "#12474B", "#0B6E6E", "#3AA39B", "#7FD1C7", "#C7F2EA"],
}
DIVERGING = ["#B42318", "#E58C85", "#F7F5F0", "#7FC1BA", "#0B6E6E"]
THEMES: dict[str, dict] = {
    "cream": {"paper": "rgba(0,0,0,0)", "plot": "rgba(0,0,0,0)", "fg": "#1B2430", "muted": "#5B6675", "grid": "#E4DFD3", "seq": "teal", "card": "#FFFFFF"},
    "light": {"paper": "#FFFFFF", "plot": "#FFFFFF", "fg": "#111827", "muted": "#6B7280", "grid": "#E5E7EB", "seq": "teal", "card": "#FFFFFF"},
    "dark": {"paper": "#0F1B22", "plot": "#0F1B22", "fg": "#E5EDF0", "muted": "#9FB0B8", "grid": "#25343C", "seq": "dark_teal", "card": "#15252D"},
    "print": {"paper": "#FFFFFF", "plot": "#FFFFFF", "fg": "#000000", "muted": "#333333", "grid": "#CCCCCC", "seq": "blue", "card": "#FFFFFF"},
}
FONT = "IBM Plex Sans, Segoe UI, Helvetica, Arial, sans-serif"
WORDS = {"blue": "ocean", "ocean": "ocean", "teal": "insightflow", "green": "forest", "forest": "forest", "orange": "sunset", "warm": "sunset", "sunset": "sunset",
         "red": "sunset", "pastel": "pastel", "soft": "pastel", "colorblind": "colorblind_safe", "colourblind": "colorblind_safe", "color blind": "colorblind_safe",
         "accessible": "colorblind_safe", "editorial": "editorial", "midnight": "midnight", "mono": "mono_teal", "monochrome": "mono_teal", "default": "insightflow"}


def palette(name: str) -> list[str]:
    return PALETTES.get(name, PALETTES["insightflow"])


def theme(name: str) -> dict:
    return THEMES.get(name, THEMES["cream"])


def sequential(theme_name: str, palette_name: str = "") -> list[str]:
    if palette_name in ("ocean", "editorial", "colorblind_safe"):
        return SEQUENTIAL["blue"]
    if palette_name in ("sunset",):
        return SEQUENTIAL["ember"]
    return SEQUENTIAL[theme(theme_name)["seq"]]


def fmt_value(v, style: str = "auto") -> str:
    if v is None or v != v:
        return "–"
    a, sign = abs(float(v)), "−" if v < 0 else ""
    if style == "integer":
        return f"{sign}{a:,.0f}"
    if style == "decimal":
        return f"{sign}{a:,.2f}"
    if style == "percent":
        return f"{sign}{(a * 100 if a <= 1.5 else a):,.1f}%"
    if style == "currency_inr":
        return f"{sign}₹{a / 1e7:.2f} Cr" if a >= 1e7 else f"{sign}₹{a / 1e5:.2f} L" if a >= 1e5 else f"{sign}₹{a:,.0f}"
    if style == "currency_usd":
        return f"{sign}${a / 1e9:.2f}B" if a >= 1e9 else f"{sign}${a / 1e6:.2f}M" if a >= 1e6 else f"{sign}${a / 1e3:.1f}K" if a >= 1e4 else f"{sign}${a:,.0f}"
    if a >= 1e9:
        return f"{sign}{a / 1e9:.2f}B"
    if a >= 1e6:
        return f"{sign}{a / 1e6:.2f}M"
    if a >= 1e4:
        return f"{sign}{a / 1e3:.1f}K"
    return f"{sign}{a:,.0f}" if a >= 100 or a == int(a) else f"{sign}{a:,.2f}"

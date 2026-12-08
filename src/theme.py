"""Colour palette estimated from the AquaPulse design mock-ups.
Single source of truth: dashboard CSS, Plotly charts and the alert card use these."""

PALETTE = {
    "sidebar": "#0B5563",       # deep teal sidebar
    "sidebar_text": "#E6F7FA",
    "bg": "#EAF8FB",            # pale aqua page background
    "card": "#FFFFFF",
    "primary": "#1B9AAA",       # teal accent (lines, bars, buttons)
    "primary_dark": "#0E7C8B",
    "text": "#0B3C49",
    "muted": "#5B8A95",
    "ok": "#2E9B5F",
    "ok_bg": "#E3F6EA",
    "warning": "#E8A317",
    "warning_bg": "#FFF1CC",
    "critical": "#D32F2F",
    "critical_bg": "#FDE3E3",
}

STATUS_STYLE = {
    "OK": ("ok", "ok_bg"),
    "Warning": ("warning", "warning_bg"),
    "Critical": ("critical", "critical_bg"),
    "Recovered": ("ok", "ok_bg"),
}

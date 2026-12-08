"""Species-specific safe ranges.

IMPORTANT: values are APPROXIMATE PLACEHOLDERS taken from the review plan.
Confirm each one against ICAR/CIFA or FAO guidance before reporting results.

Rule for each parameter:
  - "range" parameters (pH, temperature, turbidity): OK inside ok_min..ok_max,
    Warning inside warn_min..warn_max, Critical outside the warning band.
  - "low_bad" (dissolved oxygen): Critical below crit_below, Warning below ok_min.
  - "high_bad" (ammonia): Warning above ok_max, Critical above crit_above.
"""

PARAMS = ["ph", "temperature", "do", "ammonia", "turbidity"]

LABELS = {
    "ph": ("pH", ""),
    "temperature": ("Temperature", "°C"),
    "do": ("Dissolved oxygen", "mg/L"),
    "ammonia": ("Ammonia", "mg/L"),
    "turbidity": ("Turbidity", "NTU"),
}

SPECIES_THRESHOLDS = {
    "Common carp": {  # hardy, tolerates muddy water and low oxygen better than Indian major carps
        "ph":          {"type": "range", "ok": (6.5, 9.0), "warn": (6.0, 9.5)},
        "temperature": {"type": "range", "ok": (23, 30),   "warn": (18, 35)},
        "do":          {"type": "low_bad", "ok_min": 4.0, "crit_below": 2.0},
        "ammonia":     {"type": "high_bad", "ok_max": 0.03, "crit_above": 0.08},
        "turbidity":   {"type": "range", "ok": (10, 75),   "warn": (5, 140)},
    },
    "Catla": {  # surface feeder: needs well-oxygenated upper water
        "ph":          {"type": "range", "ok": (6.5, 8.5), "warn": (6.0, 9.0)},
        "temperature": {"type": "range", "ok": (26, 32),   "warn": (22, 35)},
        "do":          {"type": "low_bad", "ok_min": 5.0, "crit_below": 3.5},
        "ammonia":     {"type": "high_bad", "ok_max": 0.02, "crit_above": 0.05},
        "turbidity":   {"type": "range", "ok": (10, 50),   "warn": (5, 100)},
    },
    "Murrel": {  # air-breathing (accessory organ): tolerates low oxygen, poorer water, warmer water
        "ph":          {"type": "range", "ok": (6.5, 8.5), "warn": (5.5, 9.0)},
        "temperature": {"type": "range", "ok": (26, 33),   "warn": (20, 37)},
        "do":          {"type": "low_bad", "ok_min": 3.0, "crit_below": 1.5},
        "ammonia":     {"type": "high_bad", "ok_max": 0.05, "crit_above": 0.12},
        "turbidity":   {"type": "range", "ok": (10, 80),   "warn": (5, 150)},
    },
}

SPECIES = list(SPECIES_THRESHOLDS)

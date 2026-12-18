"""The reward menu of text-prompted units (experiments/2026-12-18-text-units).

A unit's reward is a weighted sum of a few things the game already counts, per unit per turn.
The menu is the whole design space: every unit anyone can invent is a set of weights on it.

    reward(turn) = sum_k  weight[k] * SCALE[k] * count[k](turn)

SCALE puts the terms on a comparable footing: with weight 1, each term is worth a few points
over a game for an ordinary unit (TYPICAL is that total per unit per game, measured on the base
policies). Weights are clamped to [-W_MAX, W_MAX] and their sum of magnitudes to L1_MAX, so a
prompt can ask for a silly reward but not a broken one.
"""
from __future__ import annotations

import math

W_MAX = 3.0
L1_MAX = 10.0

# name: (what is counted, scale). Order = the order of the count vector each env returns.
GATHER_MENU = {
    "delivered":     ("minerals dropped off at the base", 0.1),
    "gathered":      ("minerals picked up from hexes (delivered or not)", 0.1),
    "walked":        ("hexes walked (1 per move)", 0.05),
    "idle":          ("turns where nothing happened (no move, no pick, no drop-off)", 0.05),
    "depletion":     ("on each pick: share of that hex's capacity missing after the pick "
                      "(0 = still full, 1 = stripped bare)", 0.25),
    "far_from_base": ("distance from the base, in map radii (0 at the base, 1 at the rim), every turn", 0.1),
}

FIGHT_MENU = {
    "damage_dealt":  ("hp of damage dealt to enemies (melee hits 3, a shot hits 1)", 0.5),
    "damage_taken":  ("hp of damage taken", 0.5),
    "kills":         ("enemies killed (every unit that hit it on the killing turn gets one)", 3.0),
    "alive":         ("turns survived", 0.1),
    "near_allies":   ("allies within 2 hexes, every turn", 0.15),
    "enemy_dist":    ("hexes to the nearest enemy, every turn", 0.03),
    "walked":        ("hexes walked (1 per move)", 0.1),
    "idle":          ("turns where nothing happened (no move, no hit)", 0.1),
    "win":           ("its team won the fight (once, at the end, for each unit still standing)", 5.0),
}

MENUS = {"gatherer": GATHER_MENU, "fighter": FIGHT_MENU}

# what the base policy optimises (and what an empty prompt would get)
BASE_WEIGHTS = {
    "gatherer": {"delivered": 1.0},
    "fighter": {"damage_dealt": 1.0, "kills": 1.0, "win": 1.0, "damage_taken": -0.5},
}

# typical totals per unit per game under the base policy (filled from measurement; see README)
# (experiments/2026-12-18-text-units/units/_base/*/unit.json: gatherer on 64 held-out maps, 4 workers,
# 256 turns; fighter 3 v 3 against the rusher bot, 48 turns)
TYPICAL: dict[str, dict[str, float]] = {
    "gatherer": {"delivered": 90, "gathered": 93, "walked": 187, "idle": 0.1, "depletion": 37, "far_from_base": 92},
    "fighter": {"damage_dealt": 12, "damage_taken": 3.6, "kills": 2.5, "alive": 16, "near_allies": 24,
                "enemy_dist": 69, "walked": 2.8, "idle": 5.1, "win": 0.86},
}


class MenuError(ValueError):
    pass


def validate(weights: dict, kind: str) -> tuple[dict, list[str]]:
    """Clean a weight dict: known terms only, finite numbers, clamped to [-W_MAX, W_MAX], L1 <= L1_MAX,
    at least one non-zero. Returns (weights, notes about what was changed)."""
    menu = MENUS[kind]
    notes, out = [], {}
    if not isinstance(weights, dict):
        raise MenuError(f"weights must be a mapping, got {type(weights).__name__}")
    for k, v in weights.items():
        k2 = str(k).strip().lower()
        if k2 not in menu:
            notes.append(f"dropped unknown term {k!r} (not on the {kind} menu)")
            continue
        try:
            x = float(v)
        except (TypeError, ValueError):
            notes.append(f"dropped {k2}: {v!r} is not a number")
            continue
        if not math.isfinite(x):
            notes.append(f"dropped {k2}: not finite")
            continue
        if abs(x) > W_MAX:
            notes.append(f"clamped {k2} {x:+.2f} -> {math.copysign(W_MAX, x):+.2f}")
            x = math.copysign(W_MAX, x)
        if x != 0.0:
            out[k2] = round(x, 3)
    l1 = sum(abs(x) for x in out.values())
    if l1 > L1_MAX:
        f = L1_MAX / l1
        out = {k: round(x * f, 3) for k, x in out.items()}
        notes.append(f"scaled all weights by {f:.2f} (sum of |w| {l1:.1f} > {L1_MAX})")
    if not out:
        raise MenuError("no usable weights: a unit needs at least one non-zero term")
    return out, notes


def parse_weights(s: str) -> dict:
    """'delivered=1, depletion=-2' -> {'delivered': 1.0, 'depletion': -2.0}"""
    out = {}
    for part in s.replace(";", ",").split(","):
        if not part.strip():
            continue
        if "=" not in part and ":" not in part:
            raise MenuError(f"bad weight {part!r}: use term=value")
        k, v = part.replace(":", "=").split("=", 1)
        out[k.strip()] = v.strip()
    return out


def vector(weights: dict, kind: str) -> list[float]:
    """Effective per-count coefficients (weight * scale) in menu order."""
    return [weights.get(k, 0.0) * sc for k, (_, sc) in MENUS[kind].items()]


def describe(kind: str) -> str:
    lines = []
    for k, (d, sc) in MENUS[kind].items():
        typ = TYPICAL.get(kind, {}).get(k)
        t = f"  (ordinary unit: ~{typ:g} per game)" if typ is not None else ""
        lines.append(f"  {k:<14} {d}{t}")
    return "\n".join(lines)


def fmt_weights(w: dict) -> str:
    return ", ".join(f"{k} {v:+g}" for k, v in w.items())

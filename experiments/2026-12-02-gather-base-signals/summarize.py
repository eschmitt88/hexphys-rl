"""Collect results/*/signals.json into metrics.json and print the comparison table.

  .venv/bin/python experiments/2026-12-02-gather-base-signals/summarize.py
"""
from __future__ import annotations

import json
import statistics as stt
from pathlib import Path

HERE = Path(__file__).parent
VARIANTS = ["own_base", "own_A", "own_Acritic", "own_AB", "team_base", "team_A", "team_AB"]


def mean(xs):
    return round(stt.mean(xs), 1) if xs else None


def main():
    runs = {}
    for p in sorted((HERE / "results").glob("*_s*/signals.json")):
        runs[p.parent.name] = json.loads(p.read_text())
    table = {}
    for v in VARIANTS:
        rs = [r for k, r in runs.items() if k.rsplit("_s", 1)[0] == v]
        if not rs:
            continue
        row = dict(seeds=len(rs))
        tb = [r["heldout"]["ppo/ppo"] for r in rs]
        row["bank"] = mean([x["bank"] for x in tb])
        row["bank_by_seed"] = [round(x["bank"], 1) for x in tb]
        row["stripped_pct"] = mean([100 * x["stripped_frac"] for x in tb])
        row["minerals_left_pct"] = mean([100 * x["stock_frac"] for x in tb])
        row["workers_end"] = round(stt.mean([x["workers"] for x in tb]), 2)
        row["resampled_bank"] = mean([r["heldout"]["ppo/ppo resampled"]["bank"] for r in rs])
        row["best_N"] = [r["tune"]["best_N"] for r in rs]
        row["bank_best_rule"] = mean([r["heldout"][f"ppo/rule:{r['tune']['best_N']}:0"]["bank"] for r in rs])
        row["stripped_pct_best_rule"] = mean([100 * r["heldout"][f"ppo/rule:{r['tune']['best_N']}:0"]["stripped_frac"] for r in rs])
        row["bank_buy_to_4"] = mean([r["heldout"]["ppo/rule:4:0"]["bank"] if "ppo/rule:4:0" in r["heldout"]
                                     else r["heldout"][f"ppo/rule:{r['tune']['best_N']}:0"]["bank"] for r in rs])
        row["edge_over_best_rule"] = round(row["bank"] - row["bank_best_rule"], 1)
        abl = {}
        for name in rs[0]["ablate"]:
            if name.startswith("dials=fixed"):
                continue
            abl[name] = dict(bank_drop=mean([r["ablate"][name]["bank_drop"] for r in rs]),
                             bank_drop_by_seed=[r["ablate"][name]["bank_drop"] for r in rs],
                             stripped_pct=mean([100 * r["ablate"][name]["stripped_frac"] for r in rs]),
                             workers_end=round(stt.mean([r["ablate"][name]["workers"] for r in rs]), 2))
        fixed = {}
        for name in rs[0]["ablate"]:
            if name.startswith("dials=fixed"):
                fixed[name[12:]] = dict(bank=mean([r["ablate"][name]["bank"] for r in rs]),
                                        bank_by_seed=[round(r["ablate"][name]["bank"], 1) for r in rs],
                                        stripped_pct_by_seed=[round(100 * r["ablate"][name]["stripped_frac"], 1) for r in rs],
                                        workers_by_seed=[round(r["ablate"][name]["workers"], 2) for r in rs])
        row["ablate"] = abl
        if fixed:
            row["dials_fixed"] = fixed
        table[v] = row
    out = dict(variants=table, runs={k: dict(tune=r["tune"], heldout=r["heldout"], ablate=r["ablate"], trace=r["trace"])
                                     for k, r in runs.items()})
    (HERE / "metrics.json").write_text(json.dumps(out, indent=1))
    hdr = f"{'variant':10} {'n':>2} {'bank':>6} {'seeds':>14} {'resamp':>6} {'strip%':>6} {'left%':>5} {'wkrs':>5} {'N*':>6} {'rule':>6} {'edge':>6}"
    print(hdr)
    for v, r in table.items():
        print(f"{v:10} {r['seeds']:>2} {r['bank']:>6} {str(r['bank_by_seed']):>14} {r['resampled_bank']:>6} {r['stripped_pct']:>6} "
              f"{r['minerals_left_pct']:>5} {r['workers_end']:>5} {str(r['best_N']):>6} {r['bank_best_rule']:>6} {r['edge_over_best_rule']:>6}")
    print("\nablations (bank drop vs unablated; resampled-noise reference = |bank - resampled|):")
    for v, r in table.items():
        for n, a in r["ablate"].items():
            print(f"  {v:10} {n:28} drop {a['bank_drop']:>6} {str(a['bank_drop_by_seed']):>16}  stripped {a['stripped_pct']:>5}%  workers {a['workers_end']}")
    for v, r in table.items():
        if "dials_fixed" in r:
            print(f"\n{v} dials held fixed all game (setting index 0=-1,1=0,2=+1):")
            for n, a in r["dials_fixed"].items():
                print(f"  {n:5} bank {a['bank']:>6} {a['bank_by_seed']}  stripped% {a['stripped_pct_by_seed']}  workers {a['workers_by_seed']}")


if __name__ == "__main__":
    main()

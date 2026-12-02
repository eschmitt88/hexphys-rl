"""Re-record the "Buy workers" tab (docs/gather-data/rung3b.js) with this experiment's policies.

  .venv/bin/python -u experiments/2026-12-02-gather-base-signals/record_viewer.py <best_run> <N> [<other_run>:<label> ...]

<best_run> (results/<name>) becomes "Trained AI" and its workers play the comparison rules
(buy-to-<N>, never, ASAP); the Careful-bot runs are as before. Each <other_run> adds its trained
base + workers on the same maps, as one more entry labelled <label>. Then the Python replay writes
the end-of-game measures the viewer check compares against.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hexgather.env import DIAL_LEVELS, EnvConfig, HexGather  # noqa: E402
from hexgather.evaluate import load_base, load_policy, record, run  # noqa: E402
from hexgather.viewer_data import hex_stats, read_js, write_js  # noqa: E402

HERE = Path(__file__).parent
OUT = ROOT / "docs/gather-data/rung3b.js"
N_MAPS, SEED = 6, 778


def main():
    best, n = sys.argv[1], int(sys.argv[2])
    dev = torch.device("cuda")
    rd = HERE / "results" / best
    bnet = load_base(rd, dev)
    agents = ["ppo/ppo", f"ppo/rule:{n}:0", "ppo/never", "ppo/asap", "careful/never", "careful/asap", "careful/rule:7:0"]
    record(rd, OUT, N_MAPS, SEED, "rung3b", agents=agents, bnet=bnet)
    head, data = read_js(OUT)
    for k, spec in enumerate(sys.argv[3:]):
        name, label = spec.split(":", 1)
        od = HERE / "results" / name
        net, ck = load_policy(od / "policy.pt", dev)
        ob = load_base(od, dev)
        ecfg = EnvConfig.from_dict(ck["env"])
        env = HexGather(ecfg, N_MAPS, dev)
        maps = env.generate(SEED)
        _, acts, cum, buys, banks, dials, _ = run(env, maps, "ppo/ppo", net, seed=SEED + 1, record=True, bnet=ob)
        key = f"ppo{k + 1}/ppo"
        data["labels"][key] = label
        for b, m in enumerate(data["maps"]):
            a = acts[b]
            used = int((a != 0).any(0).nonzero().max()) + 1 if (a != 0).any() else 1
            r = dict(actions="".join(str(int(x)) for x in a[:, :used].T.reshape(-1)),
                     delivered=[round(float(x), 3) for x in cum[b]],
                     buys="".join("1" if x else "0" for x in buys[b]),
                     bank=[round(float(x), 3) for x in banks[b]])
            if ecfg.post_state or ecfg.n_dials:
                r["reads"] = dict(post=ecfg.post_state, dials=ecfg.n_dials)
            if ecfg.n_dials:
                idx = (dials[b][..., None] - torch.tensor(DIAL_LEVELS)).abs().argmin(-1)
                r["dials"] = ["".join(str(int(x)) for x in idx[:, j]) for j in range(ecfg.n_dials)]
            m["runs"][key] = r
    write_js(OUT, head, data)
    hex_stats(OUT)


if __name__ == "__main__":
    main()

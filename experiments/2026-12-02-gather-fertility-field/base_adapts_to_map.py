# Does the trained base size its workforce to the map? Held-out seed 777, 1024 maps.
# Map richness = total capacity (sum of K; every hex starts full, so = starting stock).
#   PYTHONPATH=. uv run python experiments/2026-12-02-gather-fertility-field/base_adapts_to_map.py 3 4 5 6 7
import json, sys, torch
from pathlib import Path
from hexgather.env import EnvConfig, HexGather
from hexgather.economy import base_rule
from hexgather.evaluate import load_policy, load_base
dev = torch.device("cuda"); R = Path("experiments/2026-12-02-gather-fertility-field/results/std")
net, ck = load_policy(R / "policy.pt", dev); bnet = load_base(R, dev)
cfg = EnvConfig.from_dict(ck["env"])
Ns = [int(x) for x in sys.argv[1:]] or [3, 4, 5, 6, 7]
B = 1024; env = HexGather(cfg, B, dev); maps = env.generate(777)
def play(base):
    gen = torch.Generator(device=dev).manual_seed(777); obs = env.load(maps); done = False
    with torch.no_grad():
        while not done:
            a = torch.multinomial(torch.softmax(net(obs.view(-1, obs.shape[-1]))[0], -1), 1, generator=gen).view(B, -1)
            if base == "ppo":
                bl, _ = bnet(env.base_obs()); ok = env.can_buy() & (env.t % bnet.every == 0)
                bl = torch.where(ok[:, None], bl, torch.tensor([0., -1e9], device=dev))
                buy = torch.multinomial(torch.softmax(bl, -1), 1, generator=gen).squeeze(-1).bool()
            else:
                buy = base_rule(env, base)
            obs, _, done = env.step(a, buy)
    s = env.end_stats(); return s["bank"].cpu(), s["workers"].cpu()
env.load(maps); cap = env.cap_total.cpu()
rules = [f"rule:{n}:0" for n in Ns]
res = {b: play(b) for b in ["ppo"] + rules}
w = res["ppo"][1]
out = {"corr_workers_capacity": round(torch.corrcoef(torch.stack([w, cap]))[0, 1].item(), 3)}
q = cap.quantile(torch.tensor([1 / 3, 2 / 3]))
terc = [(cap < q[0]), (cap >= q[0]) & (cap < q[1]), (cap >= q[1])]
for i, m in enumerate(terc):
    row = {b: round(res[b][0][m].mean().item(), 1) for b in res}
    row["ppo_workers"] = round(w[m].mean().item(), 2); row["capacity"] = round(cap[m].mean().item(), 1)
    best = max(rules, key=lambda b: row[b]); row["best_fixed"] = best
    out[["poor", "mid", "rich"][i]] = row
fixed = torch.stack([res[b][0] for b in rules])
out["oracle_best_fixed_N_per_map"] = round(fixed.max(0).values.mean().item(), 1)
out["ppo_bank"] = round(res["ppo"][0].mean().item(), 1)
print(json.dumps(out, indent=1))
json.dump(out, open(R.parent / "base_adapts_to_map.json", "w"), indent=1)

# Does the trained base size its workforce to the map? Held-out seed 777, 1024 maps. Run from the repo root: PYTHONPATH=. uv run python experiments/2026-11-30-gather-rung3b-threshold-game/base_adapts_to_map.py
import json, torch
from hexgather.env import EnvConfig, HexGather
from hexgather.economy import base_rule
from hexgather.evaluate import load_policy, load_base
from pathlib import Path
dev=torch.device("cuda"); R=Path("experiments/2026-11-30-gather-rung3b-threshold-game/results/std")
net,_=load_policy(R/"policy.pt",dev); bnet=load_base(R,dev)
cfg=EnvConfig(R=10,obs_k=4,T=1024,n_workers=32,n_start=1,worker_cost=20.0,n_patches=3)
B=1024; env=HexGather(cfg,B,dev); maps=env.generate(777)
def play(base):
    gen=torch.Generator(device=dev).manual_seed(777); obs=env.load(maps); done=False
    with torch.no_grad():
        while not done:
            a=torch.multinomial(torch.softmax(net(obs.view(-1,obs.shape[-1]))[0],-1),1,generator=gen).view(B,-1)
            if base=="ppo":
                bl,_=bnet(env.base_obs()); ok=env.can_buy()&(env.t%16==0)
                bl=torch.where(ok[:,None],bl,torch.tensor([0.,-1e9],device=dev))
                buy=torch.multinomial(torch.softmax(bl,-1),1,generator=gen).squeeze(-1).bool()
            else: buy=base_rule(env,base)
            obs,_,done=env.step(a,buy)
    s=env.end_stats(); return s["bank"].cpu(), s["workers"].cpu()
stock0=None
env.load(maps); stock0=env.stock0.cpu()
res={b:play(b) for b in ["ppo","rule:3:0","rule:4:0","rule:5:0","rule:6:0"]}
w=res["ppo"][1]
c=torch.corrcoef(torch.stack([w,stock0]))[0,1].item()
q=stock0.quantile(torch.tensor([1/3,2/3]))
terc=[(stock0<q[0]),(stock0>=q[0])&(stock0<q[1]),(stock0>=q[1])]
out={"corr_workers_stock0":round(c,3)}
for i,m in enumerate(terc):
    row={b:round(res[b][0][m].mean().item(),1) for b in res}
    row["ppo_workers"]=round(w[m].mean().item(),2); row["stock0"]=round(stock0[m].mean().item(),1)
    out[["poor","mid","rich"][i]]=row
# per-map oracle over fixed N
fixed=torch.stack([res[b][0] for b in ["rule:3:0","rule:4:0","rule:5:0","rule:6:0"]])
out["oracle_best_fixed_N_per_map"]=round(fixed.max(0).values.mean().item(),1)
print(json.dumps(out,indent=1))
json.dump(out,open(R.parent/"base_adapts_to_map.json","w"),indent=1)

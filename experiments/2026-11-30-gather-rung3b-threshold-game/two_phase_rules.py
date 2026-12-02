# Scripted two-phase buy rules with the final trained workers (seed 555). Run from the repo root: PYTHONPATH=. uv run python experiments/2026-11-30-gather-rung3b-threshold-game/two_phase_rules.py
import json, torch
from hexgather.env import EnvConfig, HexGather
from hexgather.economy import base_rule
from hexgather.evaluate import load_policy
dev=torch.device("cuda")
net,_=load_policy("experiments/2026-11-30-gather-rung3b-threshold-game/results/std/policy.pt",dev)
cfg=EnvConfig(R=10,obs_k=4,T=1024,n_workers=32,n_start=1,worker_cost=20.0,n_patches=3)
env=HexGather(cfg,512,dev); maps=env.generate(555)
out={}
for rule in ["rule:4:0","rule:5:0","two:4:5:400","two:4:6:400","two:4:6:300","two:4:8:300","two:4:6:200","two:4:8:200","two:3:6:300"]:
    gen=torch.Generator(device=dev).manual_seed(555); obs=env.load(maps); done=False
    with torch.no_grad():
        while not done:
            a=torch.multinomial(torch.softmax(net(obs.view(-1,obs.shape[-1]))[0],-1),1,generator=gen).view(512,-1)
            obs,_,done=env.step(a,base_rule(env,rule))
    s=env.end_stats(); out[rule]=dict(bank=round(s["bank"].mean().item(),1),se=round(s["bank"].std().item()/512**.5,1),workers=round(s["workers"].mean().item(),2),stripped=round(s["stripped_frac"].mean().item(),3))  # was patches_alive (ADR 0007); results/ keep the old field
    print(rule,out[rule],flush=True)
json.dump(out,open("experiments/2026-11-30-gather-rung3b-threshold-game/results/two_phase_rules.json","w"),indent=1)

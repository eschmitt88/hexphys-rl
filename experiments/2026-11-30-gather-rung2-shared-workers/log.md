# Log — gather-rung2-shared-workers

- 2026-11-30 ~04:00 UTC: launched team (T=256) and own (T=256) in parallel, ~156 s each. Own learned fast (483 at 27M steps); team was slow (2 at 27M, 414 at 120M, entropy still 1.3).
- Eval showed own pay strips patches but wins at T=256. Hypothesis: the horizon is too short for stripping to cost anything. Added runs own_long and team_long (T=1024, γ=0.999), ~93–150 s each.
- own_long: 1154, 0.72 patches alive, loses to careful (1312). team_long: 1236, 3.97 alive.
- Recorded viewer data: rung2.js (own), rung2long.js (own_long), rung2team.js (team_long), all on the same 6 held-out maps (seed 778). Worst JS/Python score drift is 6e-4 relative over 1024 turns (float32 vs float64).
- No runs killed; nothing outlives the session.

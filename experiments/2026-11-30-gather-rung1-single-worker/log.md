# Log — gather-rung1-single-worker

- 2026-11-30 03:40 UTC: headroom checked (GPU idle, next GPU job 09:40 UTC). Env smoke test: 1.3–2.8M env-steps/s for the scripted bots.
- Tuning before training: seed_rate 0.02 → 0.005, because spread refilled stripped cells too fast and no patch could die. The strip bot's gather threshold was raised to 0.5, because at ~0 it sat nibbling regrowth forever.
- 03:52: 3M-step smoke test, then the full 40M run (65 s). Learning took off at ~9M steps and plateaued at ~102 delivered by 25M.
- Eval: 2048 held-out maps, three settings (base, big_map, scarce). Recorded 8 maps to docs/gather-data/rung1.js; JS re-simulation matches Python (tests/viewer_check.mjs).

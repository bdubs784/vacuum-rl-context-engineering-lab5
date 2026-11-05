---
name: submit-check
description: Check the Lab 5 submission deliverables before turning in.
disable-model-invocation: true
---
# Lab 5 submission check

1. Run `python .claude/skills/submit-check/check.py` and show its output.
2. For each FAIL, give a one-line fix. Do not fix anything unless asked.
3. Remind about the items a script can't check:
   - Video is at most 3 minutes, shared by private link (or uploaded as MP4).
   - Both members present for a fair share of the time, faces on camera, professional background.
   - Video covers the code-feature decisions (hooks, sub-agents, skills), the hyperparameter
     choices (`results/hyperparams.md`), and the running solution.

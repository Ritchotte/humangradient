# What counts as failure

I wrote these before running the real model, so I can't move the line after I
see the numbers. `experiment/checks.py` reads the results and applies them.

| Check | It fails if | What I do |
| --- | --- | --- |
| Uncertainty signal | Below 0.6 on the pool, where 0.5 is a coin flip | Fix the signal. The public run stays closed. |
| Damage | It loses more facts than it gains, or over 5% of the 300 it knew well | Fix the training. The public run stays closed. |
| Own picks against random | The 95% range over 10 starts includes zero | Publish "no clear benefit". |
| Crowd quality | Under 80% of agreed answers are right | Report it, and don't blame the model. |

The first two decide if the public run opens. The third doesn't. If its own picks
only tie with random ones, I can still run it, and the site says so.

The training settings get picked once, on 200 questions that aren't used for
anything else. After that they're frozen in `results/settings-gemma.json`.

I ran this whole path with the pretend model first. Those numbers only show that
the code works, and they aren't in `results/`.

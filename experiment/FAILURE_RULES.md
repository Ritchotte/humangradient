# What counts as failure

I wrote these on Dec 23, 2026, before running the real model, so I can't move the line after I see the
numbers. `experiment/checks.py` reads the results and applies them.

| Check | It fails if | What I do |
| --- | --- | --- |
| Uncertainty signal | Below 0.6 on the pool, where 0.5 is a coin flip | Fix the signal. The public run stays closed. |
| Damage | It loses more facts than it gains, or over 5% of the 300 it knew well | Fix the training. The public run stays closed. |
| Own picks against random gaps | See below | Publish it, whatever it says. |
| Crowd quality | Under 80% of agreed answers are right | Report it, and don't blame the model. |

The first two decide if the public run opens. The third doesn't. If its own picks are no better, I can
still run it, and the site says so.

The training settings get picked once, on 240 questions that aren't used for anything else. After that
they're frozen in `results/settings-gemma.json`.

## Own picks against random gaps

**The question:** out of 100 things it doesn't know, does it learn more of them when it picked them
itself? The other side is random picks from what it gets wrong. Ten starts, each with its own pool, and
the difference is taken start by start with a 95% range.

| Result | When |
| --- | --- |
| Its own picks taught it more, or less | The range leaves out zero, and the difference is at least 5 |
| No difference that matters | The whole range is between -5 and 5 |
| Can't tell | Anything else |

**The smallest win that matters is 5 facts in 100.** Anything smaller is hard to tell from chance with
ten starts. I set it on Dec 24, 2026, before the tuning and the rehearsal.

I also report three numbers with no pass or fail: how many of its picks were gaps next to plain random
picks, how many facts each side lost, and what gets lost when training teaches nothing new.

## Changes

**Dec 24, 2026.** After two short tests on the real model and before any tuning or rehearsal. A review
found that the main comparison was nearly settled in advance.

- The rival used to be plain random picks. Its own picks land on about 97 gaps in 100 and random ones
  on about 74, so it would have won before any training. That's still reported, but it isn't the result.
- "No clear benefit" used to cover both "there's no difference" and "I can't tell". Now they're
  separate.
- Every start used to share one pool of 500. Now each has its own.
- What it gets scored on is a rewording from a bigger model now. The small model's own rewordings often
  changed the question.
- The tuning set went from 200 questions to 240.
- The signal and damage limits are the same as on Dec 23.

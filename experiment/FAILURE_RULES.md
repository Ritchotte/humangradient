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

The training settings get picked once, on questions that aren't used for anything else. They have to learn
at least 80 of 100 new facts and forget at most 5% of the old ones, on the half of about 250 the winner is
picked on and on the other half too. **None did.** The rehearsal and the confident-mistake test start anyway,
with one of the two closest, frozen in `results/settings-gemma.json`. I changed that rule after seeing the
results, and the last entry under Changes says how. Every result from both carries a line that says so.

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

**Dec 27, 2026.** After the first tuning, where every setting forgot 10% to 12%, and before the second.

- Tuning used to freeze whatever forgot the least, even if that was over the limit. Now it has to be at 5%
  or less. The limit is the same.
- Forgetting is measured on about 300 facts in tuning, and not 109.
- "Joseph R. Biden" now counts for Joe Biden, and "The Wind Waker" for "The Legend of Zelda: The Wind
  Waker". The rule is in `brain/answers.py` and it's the same for every setting and every step. It changes
  the mark on 3 of the first 4,715 answers.

**Later on Dec 27, 2026.** After the second tuning, where nothing passed, and before trying gentler training.

- Now 22 versions get compared, and the best of that many looks better than it is. So the winner is picked on
  one half of the old facts and has to pass the 5% limit on the other half too. If it doesn't, nothing is
  frozen, and the next best doesn't get a turn.
- Then 15 more, which stay close to the original model while they learn. Same limits and the same two halves.
- Then a last round of 10 around the best of those, which had passed the first half and failed the second. The
  limits stay. The earlier versions had their turn, so only these 10 can win. No more tuning after this,
  whatever comes out.

**Dec 28, 2026.** After all the tuning, where nothing passed, and before the rehearsal or the confident-mistake
test. This one makes a rule looser after a fail, so read the results with that in mind.

- **Before:** "If none do, nothing gets frozen and the rehearsal doesn't start."
- **Now:** both experiments may start with version D, one of the two closest. Its numbers: it learned 80 of 100 new
  facts and forgot 12 of 251 old ones, 4.8%. It forgot 4 of 124 on the first half, which passes. On the half that
  confirms a winner it forgot 8 of 127, and 6 is the most allowed, so **it failed**.
- **Where the old rule came from:** on Dec 23 there was no such stop. Tuning froze whatever forgot the least, and
  the 5% limit only decided if the public run opens. I added the stop on Dec 27, after the first tuning. This
  goes most of the way back to the first version, but I did it knowing the results.
- **Why D and not J:** J learned 81 of 100 and forgot the same 12 of 251. On the confirming half it forgot 7, one
  fewer than D, which is well within luck. But it takes three passes and D takes one, so D costs less than half
  as much to run. Cost is the only reason.
- **Why it's still worth running:** both sides of each comparison train the same way, so forgetting a bit too
  much doesn't favour one of them.
- **What stays:** the damage check. If the rehearsal loses more than it gains, or over 5% of the 300 facts it
  knew well, the public run stays closed. No tuning has touched those 300.

**Later on Dec 28, 2026.** Before the rehearsal has run.

- The training holds the model to its original answers on 2,475 other questions. Some of those answers are also
  mistakes from the pool, which would hold the mistake in place. That was so for 25% of all its gaps, but only 20%
  of the 100 it's least sure about, so its own picks had a small head start. Now each start leaves those out, which
  is 231 to 293 of them. All three arms of a start hold the same ones.
- **How likely it is to find anything.** I tried this with pretend results on the real pools. In tuning these
  settings learned 80 of 100, so there's room for a difference of 5 both ways. If its own picks really teach it 5
  more in 100, ten starts call it a win about half the time. For 7 it's 5 times in 6, and for 8 about 19 in 20. If
  there's no difference at all, it comes out as "no difference that matters" about half the time and "can't tell"
  the other half.
- What I've seen so far points to a small difference. In tuning, the least sure third of the lessons got learned 82%
  of the time, against 80% for all of them. So "can't tell" is a likely ending, and I'd publish that too.
- Twenty starts wouldn't help much with a difference of 5, and they'd cost twice as much. It stays at ten.

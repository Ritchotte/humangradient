# Is a confident mistake easier to fix?

I wrote this before running any of it, up to "What came out" at the end. `experiment/mistakes.py` does what it says
here.

People fix a mistake more easily when they were sure of it. Psychologists call that hypercorrection.
Gemma gave the same wrong answer ten times out of ten on 625 of 4,715 questions. **If I teach it the
right answers, do those get fixed sooner than the mistakes it was unsure about?**

It could go either way. A confident mistake might be a stronger wrong memory, and harder to move. I
found no paper that tests this on a language model, though I could have missed one.

## The two groups

- **Sure:** the same wrong answer in all ten tries.
- **Unsure:** wrong, and its ten tries were scattered, with an entropy of at least 1.4.

Both leave out:

- questions it got right even once in ten tries, because it may half know those
- answers that are only part of the right one
- answers that just repeat words from the question, like "God of War" for "Which God of War game...?"
- near-copies of another question

The questions in the two groups aren't used anywhere else in the project.

Every sure mistake gets a partner from the unsure ones: the same topic, and right answers and
questions of about the same length. That way a difference isn't just "songs are harder than cities".

An AI checks every question first and looks up the answers. It doesn't see which group a question is in
or what the small model said. A question goes if the listed answer is wrong, out of date, or isn't the
only one. Then I read the ones it couldn't settle, plus 30 random ones to check its work. On those 30 we agreed on
25 the first time. Two questions were in there twice in other words, so the second of each went too. The
verdicts are in `checked_mistakes.csv`.

The check can also correct the listed answers, or add other forms of them. Short forms only count when
they're the whole answer, so "Harris" is right for Kamala Harris and "Ed Harris" isn't. If the model turns
out to have been right, it wasn't a mistake, and the question goes.

If one of a pair goes, both go. A pair also goes if either question has no good rewording to test with.
If fewer than 60 pairs are left, I draw more with the same rule and the same random order, starting where
the first draw stopped, and they get the same check. That only happens before any training. I report how
many questions each group lost.

## The training

Pairs are dealt into blocks of about 20. For each block it learns either the 20 sure ones or the 20
unsure ones, mixed with the same known facts, from the original model. It does that for 1, 2 and 3
passes, because after enough passes both would be learned and there'd be nothing to see. All of it runs
three times with a different order and a different mix of known facts.

## What I measure

| | Measure |
| --- | --- |
| **Main result** | The share fixed, averaged over 1, 2 and 3 passes, sure minus unsure |
| Damage | How many of the 300 known facts it loses after 3 passes, by group |
| Does the mistake come back? | How many of ten tries after 3 passes give the old wrong answer |

"Fixed" means it gives the right answer to a rewording it never trained on. A pair only counts if both
questions were still wrong in that rewording before training.

## How big a difference counts

**15 in 100.** Smaller than that wouldn't change how anyone picks what to teach.

- **Sure ones are easier, or harder:** the 95% range leaves out zero, and the difference is at least 15.
- **No difference that matters:** the whole range is between -15 and 15.
- **Can't tell:** anything else. That's a result too, and I'd report it that way.

I need at least 60 pairs after that. If a pair's difference varies by about 0.42, which is a guess,
60 pairs give a range of about 11 either way, and an 80% chance of catching a real difference of 15. The
sheet has 100 pairs. In a first check of 60 questions about one in six looked doubtful, and that would cost
about a third of the pairs.

## What it can't show

- One small model and trivia. It says nothing about bigger models.
- The groups aren't random. Something else about sure mistakes could be the cause. Matching covers topic
  and length, and nothing more.
- Why it happens.

## Changes

**Dec 28, 2026.** Before any of it ran.

- **The training settings did not pass tuning.** They learned 80 of 100 new facts and forgot 12 of 251 old ones,
  but 8 of 127 on the half that confirms it, and 6 is the most allowed. I decided to run this anyway, after
  seeing that. [The failure rules](FAILURE_RULES.md) have the details, and every result from here says so too.
- With those settings the model doesn't practise known facts next to the lessons. It's held to its original
  answers on other questions, right or wrong. Both groups get the same ones.
- **148 of those 2,475 other questions are left out here**, because the answer the training would hold in place
  is also an old mistake of one of the 74 pairs. It was 31 of the sure mistakes and 17 of the unsure ones, so
  leaving them in could have made the sure ones look harder to fix. The 2,327 that are left have the same mix
  of topics, and one training uses at most 760 of them. Everything else about the settings is the same.
- 74 pairs are left after the check, in four blocks of 18 or 19.

The groups, what gets measured and how big a difference counts are all the same as before.

## What came out

It ran once, on Dec 28, 2026: 72 trainings in 46 minutes, for about 84 cents. Everything above was written before
that. **The training settings did not pass tuning**, and that goes for all of this.

**No difference that matters.** Sure mistakes got fixed 91 times in 100 and unsure ones 89. The difference is 1.9,
with a 95% range from -4.9 to 8.6, and that's all inside the 15 I set. So being sure of a wrong answer didn't make it
harder to fix with this training, or easier.

72 of the 74 pairs counted, and the plan needed 60. The other two had a question it got right in the test wording
before any training.

| | Sure | Unsure |
| --- | --- | --- |
| Fixed after 1 pass | 90% | 82% |
| Fixed after 2 passes | 91% | 93% |
| Fixed after 3 passes | 93% | 93% |
| Known facts lost after 3 passes, out of the 276 it had right | 6.4 | 4.6 |
| Old mistake in 100 tries, before | 99.6 | 19.6 |
| Old mistake in 100 tries, after 3 passes | 3.8 | 0.5 |

**The weak spot is that the training worked too well.** One pass already fixed 8 or 9 in 10, so there wasn't much
room for a difference of 15 to show up. I used 1, 2 and 3 passes to avoid that, and it wasn't enough. After one pass
alone the sure ones were ahead by 7, with a range from -2 to 17. I only looked at that afterwards, and it can't tell
either way. Lighter training might show a difference, and this test can't rule that out.

The old mistake does come back a bit more for the sure ones, but it started at almost every try. 30 of the 81 times
are one question: it was asked who led the country that attacked Pearl Harbor, and it kept saying Japan.

Five sure mistakes and five unsure ones got fixed less than half the time. At least one is strict marking: it
said London, and the listed answer is England. I left them all wrong.

The raw answers are in `results/mistakes-gemma.jsonl` and the summary is in `results/mistakes-gemma.json`.

# The experiment

**Does a small model learn more facts from the questions it's least sure about than from random
ones?**

Two short tests have run on the real model, and [they're written up below](#tests-so-far). The
experiment itself hasn't. This page says how it works, so the method is fixed before there are results to
be tempted by. [FAILURE_RULES.md](../experiment/FAILURE_RULES.md) says what would make me stop or report
a failure, and what I changed.

Others disagree about the answer.
[One study](https://arxiv.org/html/2403.01165v2) found picking by uncertainty no better than random
with this kind of training. [Another](https://arxiv.org/html/2603.17566v1) found it clearly helped, on
bigger models and thousands of questions. Mine is 1B parameters, up to 100 questions, and in the
public run the answers come from strangers.

## The model

Gemma 3 1B, instruction tuned. It knows some facts and misses many, which the comparison needs. It
also has a published set of tools for looking inside, Gemma Scope 2.

## The questions

They come from Mintaka's training file, 14,000 questions. I keep ones with a single short answer that
doesn't change over time and isn't easy to guess. That leaves 4,715. The model got 1,236 of them right.

Then some more have to go. 374 are near-copies of another question with the same answer, and training on
one would teach the other. A question with no good rewording can be replayed in training but never
scored. The rest become separate sets:

| Set | Size | What it's for |
| --- | --- | --- |
| Known | 300 | Things it knew well, to measure damage |
| Tuning | 240, half known | Choosing the training settings, once |
| Forgetting | Up to 330 | Things it knew well, to measure forgetting while tuning. Includes the known half of tuning |
| Replay | 50 to 1,000 | Known facts mixed into training, scored nowhere |
| Pool | 500 | The questions it can pick from on the site |
| Ten more pools | 500 each | One for every start of the rehearsal |

Apart from that known half, the first four share nothing with any other set. The pools are drawn from what's
left, so two of them share some questions. Every pool has as many known facts as the whole dataset does.

I read the whole site pool by hand before it's used, without seeing what the model said. I don't read the
other ten. In a check of 120 random questions, 6 had a wrong, outdated or incomplete answer. That adds
noise to every arm alike.

**The rewordings** are what I score with, so they have to ask the same thing. The model wrote the first
ones itself, and in a check of 60, at least ten had changed the question. "What is the second longest
river in the world?" had become a list of the top three. So a bigger model, Qwen3 8B, writes them again.
The names, numbers and words like "third" have to survive, and then it checks if both questions have the
same answer.

The bigger model marks its own work there, so its rewordings have to pass one more test. This rule was
set on Dec 24, 2026, before any of them were written. An AI reads a random 100 of the kept ones
(`experiment.reword --read`, seed 0) next to the originals. A rewording is bad if it could have a
different right answer, asks for something else, or gives the answer away. If more than 3 of the 100 are
bad, I don't use any of them.

It kept a rewording for 3,643 of the 4,715 questions. In a first batch of 64 the check on names and numbers
threw out good ones over spelling, like "Tupac's" for "Tupac", so I fixed that and the instructions
before the full run. Then two AIs read the same 100 separately. One marked 2 as bad, and the other marked
those 2 and one more. That's 3, right at the limit. So about 3 in 100 of the rest are probably bad too,
and it could be as many as 9. The three are left out.

## Uncertainty

I ask each question ten times at temperature 1 (top-p 0.9, top-k 50) and group answers that mean the
same. The score is the entropy of the group sizes, a simple form of
[semantic entropy](https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750). Zero means the same answer ten
times. The model picks the highest scores, with at most two per category so a round isn't ten chess
questions. Ties are broken at random.

Whether that signal is any good gets measured first, as AUROC against what the model really gets
wrong. Under 0.6, the experiment stops there.

**The blind spot:** a model that's sure and wrong looks the same as one that's sure and right.

## Training

LoRA, rank 8, on the MLP layers, 3 passes, batches of 16. Each lesson is written eight ways with the
same short answer, and only the answer counts towards the loss. Known facts from the replay set are
mixed in. Every round starts from the original model again, for
[these reasons](fresh-adapter.md).

What gets tuned is the learning rate, the number of known facts per new one, the passes, and how far the
finished add-on gets turned down. The winner learns at least 80% of new facts and forgets the least, and 5% is
the most it can forget. Then it's frozen. In the end nothing passed, and the experiments start with one
of the two closest. See the end of this page.

## The rehearsal

This is the evidence. The dataset's answers stand in for people.

- Three arms: its own picks, random picks, and random picks from what it gets wrong.
- 100 questions per arm, in rounds of ten, choosing again after each round.
- Ten random starts, each with its own pool of 500.
- Scoring is on that whole pool and the 300 known facts, in a wording training never used. Otherwise I'd
  be testing its memory of one sentence.
- Each start also trains once on facts it already knew and nothing else. What gets lost there is the cost
  of training itself.
- Then ten more starts of its own picks, with 20% of the lessons made wrong.
- Every answer to every question in every round gets saved, so anyone can work the numbers out again.

**Why not only compare with random picks?** Doubt goes with being wrong, so its own picks are nearly all
gaps and random ones aren't. It would win by finding more gaps, before any training. That's useful, and I
report it. But the fair question is what happens next: given a gap it chose and a gap it didn't, which one
does it learn better?

So the main result is facts learned per 100 gaps, own picks minus random gaps, paired by start, with a 95%
range from the t distribution over ten starts. The ten pools have 2,212 different questions in their 5,000 places,
so the starts aren't fully separate, and the range is a bit narrower than it should be.

## The public run

50 questions per arm, once, with people's answers. One run is too few to prove anything, so it's the
demonstration and not the evidence. People's answers are never corrected. If two people agree on
something wrong, the model learns it, and the site shows how often that happened.

## Looking inside

For 200 fixed questions I compare the original and trained models at layers 13 and 17, at the last
token of the question, through Gemma Scope's 16k features. The same comparison runs for an add-on
trained on the same questions with their answers shuffled. Only features that moved more than they did
there light up.

That supports "these features responded differently after this round". It doesn't support "this is
where the fact is stored". The labels were written by another AI model and can be wrong. The features
were also learned from the original model, so they
[can miss small changes](https://arxiv.org/html/2603.04426).

## What a win would mean

That the model knows something about what it doesn't know, so it wastes less of people's time. It
wouldn't mean the model got smarter in general, since these facts have little to do with each other.

## The second experiment

[Is a confident mistake easier to fix?](../experiment/CONFIDENT_MISTAKES.md) has its own plan, written
before any of it ran. **It came out as no difference that matters:** sure mistakes got fixed 91 times in 100 and
unsure ones 89. The training settings behind it didn't pass tuning, and they fixed nearly everything in one pass, so
a difference had little room to show.

## Tests so far

All on a rented GPU. The first two were on Dec 24, 2026, the third on Dec 26 and the fourth on Dec 27.

**The first one** asked 200 questions and taught ten it got wrong, with my starting guesses (a
learning rate of 3e-4, 10 passes and one known fact per new one). It learned all ten and
forgot 14 of 39 facts it knew. Far too many.

**The second one** asked all 4,715. Uncertainty scored 0.80 at telling right from wrong. The more its ten
tries disagreed, the less often it was right:

| Entropy | Questions | Right |
| --- | --- | --- |
| 0, always the same answer | 1,425 | 56% |
| up to 0.7 | 886 | 27% |
| 0.7 to 1.4 | 965 | 14% |
| 1.4 to 2 | 872 | 6% |
| above 2 | 567 | 2% |

625 of those 1,425 were the same wrong answer every time.

Then it tried twelve gentler ways to train on 20 lessons. Forgetting is out of 112 facts:

| Learning rate | Passes | Known facts per new one | Learned | Forgot |
| --- | --- | --- | --- | --- |
| 5e-5 | 3 | 1 | 95% | 11% |
| 5e-5 | 3 | 5 | 100% | 6% |
| 5e-5 | 6 | 1 | 100% | 12% |
| 5e-5 | 6 | 5 | 100% | 7% |
| 1e-4 | 3 | 1 | 95% | 12% |
| 1e-4 | 3 | 5 | 100% | 7% |
| 1e-4 | 6 | 1 | 90% | 16% |
| 1e-4 | 6 | 5 | 95% | 9% |
| 3e-4 | 3 | 1 | 100% | 14% |
| 3e-4 | 3 | 5 | 95% | 12% |
| 3e-4 | 6 | 1 | 100% | 14% |
| 3e-4 | 6 | 5 | 95% | 11% |

Five known facts beat one in all six pairs, so tuning starts from there. The rest are close, and it's one
seed and 20 lessons. The real rounds go up to 100, which may forget more.

**A bug I found this way:** after training, the original model gave 4 of 150 answers differently, with
exactly the same weights. The library had downloaded faster GPU code when training started and kept using
it, so before and after weren't running the same thing. I turned that off, and in the third test all 240
answers stayed the same. The rehearsal asks the original model again at the end of every start, to check.

**The third one** was the tuning, with 100 lessons at a time. Forgetting is out of 109 facts:

| Learning rate | Known facts per new one | Learned | Forgot | 95% range |
| --- | --- | --- | --- | --- |
| 2e-5 | 5 | 91% | 12% | 7% to 20% |
| 2e-5 | 10 | 94% | 12% | 7% to 20% |
| 5e-5 | 5 | 94% | 11% | 6% to 18% |
| 5e-5 | 10 | 96% | 11% | 6% to 18% |
| 1e-4 | 5 | 96% | 10% | 5% to 17% |
| 1e-4 | 10 | 96% | 12% | 7% to 20% |

So it can learn 100 facts at once, but every setting forgets about twice my 5% limit. By the rule the winner
is 1e-4 with 5 known facts, since it forgot the least. That's one or two facts fewer than the others, so it
means nothing. One of the "lost" answers in every row is "Joseph R. Biden" for Joe Biden. Counting it as right
wouldn't save any of them.

A five times higher rate made no difference, and neither did twice as many known facts. My guess is that the
known facts repeat too much. There are only 189 different ones to mix in, for 500 or 1,000 places.

**A mistake of mine:** I first measured forgetting on the wrong facts, and got 37% to 41%. The split had
just taken 300 facts it knows well out of the line, and the 120 that came next were mostly lucky answers.
Before any training, the model got those right in only half of its ten tries. I fixed the split and asked
the same six add-ons about 120 facts it got right in at least nine of ten tries. 11 of those went, because
it missed them in the new wording even before training or had been taught them.

**The fourth one** is tuning again with more varied practice. I wrote this part before it ran.

- **More facts:** the model gets asked about 4,000 more questions. They're the two parts of Mintaka I
  hadn't touched, and two kinds I'd left out, superlatives and questions with a "not" in them. Near-copies
  of anything I already use are out.
- **Practice:** what it gets right joins the old facts, up to 1,000.
- **Measuring:** up to 330 facts it gets right in at least nine of ten tries, and never trains on. 120
  are from last time. The new ones are the same kinds of question as the pool. Ones it misses in the new
  wording before training don't count.
- **The new wordings:** an AI reads all of them before any training. Bad ones go in `dropped.csv`.
- **Settings:** learning rates 2e-5 and 1e-4, each with 5 and 10 known facts per lesson, and 100 lessons.
- **A pass:** learns at least 80 of 100 and forgets at most 5%. If several pass, the one that forgot the
  least wins, then the one that learned the most. If none do, nothing gets frozen.
- **One more try that can't win:** 50 lessons at 1e-4 with 5 known, because the public run teaches 50.

**Changed after asking, before any training.** It got 688 of 3,754 right and knew 272 of the usable kind well.
225 of those have a good rewording, and 3 more were bad when read. Then I saw that some were the same fact
in other words, like Mario's brother four times. That would hide forgetting, if one is in practice and the
other gets measured. So now nothing in practice has the same answer as anything measured, here or in the
300 known facts, and each answer is measured once among the new ones. That leaves 412 facts to practise
on and 276 to measure. In the third test, 28 of the 120 measured facts shared an answer with practice.

With about 250 that count, a measured 5% means somewhere between about 3% and 9%.

**What came out.** Nothing passed, so nothing is frozen and the rehearsal waits. 251 of the 276 count:

| Learning rate | Known facts per new one | Lessons | Learned | Forgot | 95% range |
| --- | --- | --- | --- | --- | --- |
| 2e-5 | 5 | 100 | 93% | 33 of 251, 13% | 9% to 18% |
| 2e-5 | 10 | 100 | 95% | 35 of 251, 14% | 10% to 19% |
| 1e-4 | 5 | 100 | 99% | 34 of 251, 14% | 10% to 18% |
| 1e-4 | 10 | 100 | 95% | 41 of 251, 16% | 12% to 22% |
| 1e-4 | 5 | 50 | 98% | 31 of 251, 12% | 9% to 17% |

My guess was wrong. It had 412 different facts to practise on and not 189, and it forgot as much as before.
Teaching 50 at once didn't help much either. On the 107 measured facts from last time it lost 10 to 13, about
the same as then.

It's mostly the same facts each time. All four trainings with 100 lessons lost the same 26. A few of the
"lost" answers are nearly right, like "The Elder Scrolls: Skyrim" without the V, but far too few to matter.

It learns more than the 80% it needs, so there's room to train it less. That's what I'd try next: the same
add-ons at part of their strength, and one pass over the lessons, not three.

**The fifth one** is gentler training. I wrote this part before it ran.

- **Turned down:** the five add-ons from the fourth test at 25%, 50% and 75% of their strength. An add-on is a
  change to the model's weights, so I can apply only part of it. Nothing gets trained for this.
- **Shorter:** two new trainings with one pass over the lessons and not three, at 2e-5 and 1e-4, both with 5
  known facts per lesson and 100 lessons.
- **The same facts** as in the fourth test, to teach and to measure.
- **A pass** is the same too: learns at least 80 of 100 and forgets at most 5%. The 50 lessons still can't win.
- **Against luck:** that's 17 new versions on the same 251 facts, and the best of 17 looks better than it is.
  So the facts are split in two halves at random. The winner is the one that forgets the least on the first
  half, and it also has to be at 5% or less on the second. If it isn't, nothing gets frozen and I don't try
  the next best. The forgetting I'd quote for a winner is the second half's.

A half is about 125 facts, so 5% is 6 of them. The 300 known facts stay out of this. They check the winner
again in the rehearsal.

**What came out.** Nothing passed, so nothing is frozen. Learned and forgot, out of 251 again:

| Learning rate | Known per new | Lessons | Passes | 25% strength | 50% | 75% | Full |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2e-5 | 5 | 100 | 3 | 13%, 3% | 47%, 7% | 82%, 10% | 93%, 13% |
| 2e-5 | 10 | 100 | 3 | 10%, 4% | 54%, 8% | 84%, 10% | 95%, 14% |
| 1e-4 | 5 | 100 | 3 | 19%, 4% | 69%, 8% | 94%, 11% | 99%, 14% |
| 1e-4 | 10 | 100 | 3 | 23%, 3% | 74%, 8% | 93%, 12% | 95%, 16% |
| 1e-4 | 5 | 50 | 3 | 18%, 3% | 72%, 6% | 90%, 10% | 98%, 12% |
| 2e-5 | 5 | 100 | 1 | | | | 64%, 9% |
| 1e-4 | 5 | 100 | 1 | | | | 96%, 12% |

The range on forgetting is about 3 points either way at 5%, and 4 to 5 at 12%. No winner on the first half, so
the second half wasn't needed.

Less forgetting always came with less learning. Every version that learned 80% forgot about 10% or more, and every
version under 5% learned less than a quarter of the lessons. So the settings I have can't fix this. The training
itself has to change.

One useful thing: at 1e-4, one pass learns 96% and forgets no more than three do, in a third of the time.

**What I'd try next** is keeping the model close to its original answers while it learns, which is called
self-distillation.

**The sixth one** is that. I wrote this part before it ran.

While it trains, there's a second cost: how far its chances for each next word have moved from the original
model's (KL divergence). It's worked out on the answers, never on the questions. The original model is the same
one with the add-on switched off, so it needs no second copy.

Two studies did this, in two different ways:

- [One](https://arxiv.org/html/2604.15574) with a model of 1.5B parameters. Plain training cost it about 15
  points on facts it knew, and this cut that to about 2 while it still learned the new ones. The second cost
  counts on everything it trains on, new facts included, at a weight of 1 and a temperature of 0.5. It teaches
  thousands of facts, and its original model had already practised known facts for one round.
- [The other](https://arxiv.org/pdf/2608.20794) with models of 3B to 8B and add-ons like mine. It holds the model
  still on 10,000 bits of Wikipedia that have nothing to do with the lessons, at a weight of 1.5 and with the
  KL the other way round. It got back only part of the loss, but repeating old text in the normal way was often
  worse than doing nothing.

I couldn't open either one's appendix, so I don't know how much their weights matter or how long they trained.

So I try both ways. All five start from 1e-4 with 100 lessons, and 5 rows to hold it still for each lesson row.
Temperature is 0.5 throughout.

| Version | Where the second cost counts | Weight | Passes |
| --- | --- | --- | --- |
| A | Lessons and old facts, and it still trains on both | 1 | 1 |
| B | The same | 1 | 3 |
| C | Only the 412 old facts, and it doesn't train on them any other way | 5 | 1 |
| D | 2,475 questions with the model's own answer, right or wrong, the same way as C | 1 | 1 |
| E | The same as D | 5 | 1 |

A and B are closest to the first study, D and E to the second. C against E shows if the number of different
questions matters. The 2,475 are the ones I asked for the fourth test. None has the same answer as anything
measured, neither the right answer nor the one the model gave.

Each also gets tried at 50% and 75% strength, so that's 15 new versions. **The pass rule stays the same:** learn
at least 80 of 100, forget at most 5% on the first half of the facts, and at most 5% on the second half too. The
one that forgets the least on the first half is the only one that gets to the second.

Before the first step the second cost has to be zero, because nothing has moved yet. Training stops if it isn't.

**What came out.** D came close, and still fails. Nothing is frozen. Learned and forgot, out of 251:

| Version | 50% strength | 75% | Full |
| --- | --- | --- | --- |
| A: everything, weight 1, 1 pass | 10%, 2% | 25%, 4% | 42%, 6% |
| B: everything, weight 1, 3 passes | 10%, 2% | 28%, 3% | 59%, 6% |
| C: 412 old facts, weight 5 | 27%, 3% | 56%, 4% | 67%, 4% |
| D: 2,475 questions, weight 1 | 34%, 2% | 61%, 4% | **80%, 5%** |
| E: 2,475 questions, weight 5 | 18%, 2% | 43%, 3% | 57%, 4% |

D at full strength was the only one to learn 80%, exactly at the floor. It forgot 4 of the 124 facts in the
first half, 3.2%, so it was the winner. Then it forgot 8 of 127 in the second half, 6.3%. Six is the most that's
allowed there. On all 251 it's 12, or 4.8%, and the real number is probably between 2% and 8%. That would have
passed without the second half, which is why the second half is there.

It's still the first thing that worked. The same training without the second cost lost 31 of the same 251 facts,
and D lost 12. 23 facts were only lost without it, and 4 only with it, which is far from chance. It learned less
too, 80% against 96%. But turning the plain training down until it learned about 80% still left it forgetting
about 10%.

Holding the model still on many different questions helped more than on the 412 old facts, even though it gets
most of the 2,475 wrong. And holding it still on the lessons themselves mostly stopped it from learning them.

**The seventh one** is five more trainings around D. I wrote this part before it ran.

They all hold the model still on the same 2,475 questions as D, with 100 lessons and 5 rows of those for each
lesson row. D had a learning rate of 1e-4, weight 1 and one pass. These learn more, and are held harder to make
up for it:

| Version | Learning rate | Weight | Passes |
| --- | --- | --- | --- |
| F | 2e-4 | 2 | 1 |
| G | 2e-4 | 5 | 1 |
| H | 4e-4 | 5 | 1 |
| I | 1e-4 | 2 | 2 |
| J | 1e-4 | 5 | 3 |

Each also gets tried at 75% strength, so that's 10 new versions. **The pass rule is the same:** learn at least 80
of 100, and forget at most 5% on the first half and at most 5% on the second. The one that forgets the least on
the first half is the only one that gets to the second. The earlier versions had their turn, D included, so only
these 10 can win.

**This is the last tuning round, whatever comes out.** Every extra round makes a lucky pass more likely, and the
second half has now been used once, for D. So a pass here is a little weaker than it looks. The clean check is
the 300 known facts in the rehearsal, which no training or tuning has touched. If those say more than 5% was
lost, the damage check fails, even if this passed.

**What came out.** Nothing passed, so nothing is frozen, and there's no more tuning. Forgotten facts are out of
124 on the first half and 127 on the second. 6 is the most allowed on each.

| Version | Learned | Forgot, all 251 | First half | Second half |
| --- | --- | --- | --- | --- |
| F: 2e-4, weight 2, 1 pass | 85% | 19, 8% | 7 | 12 |
| G: 2e-4, weight 5, 1 pass | 62% | 16, 6% | 7 | 9 |
| H: 4e-4, weight 5, 1 pass | 69% | 34, 14% | 15 | 19 |
| I: 1e-4, weight 2, 2 passes | 87% | 14, 6% | 7 | 7 |
| J: 1e-4, weight 5, 3 passes | 81% | 12, 5% | 5 | **7** |
| F at 75% | 70% | 13, 5% | 5 | 8 |
| G at 75% | 45% | 10, 4% | 5 | 5 |
| H at 75% | 60% | 23, 9% | 7 | 16 |
| I at 75% | 72% | 9, 4% | 4 | 5 |
| J at 75% | 66% | 8, 3% | 3 | 5 |

J was the only one to learn 80% and pass the first half. Then it missed the second by one fact. One of the seven
is "Anne" for Anne Boleyn, which a person might let through. I decided how to mark before this ran, so it stays
wrong.

A higher learning rate made it worse. J and D end up in the same place, 12 of 251, so the real number for this
kind of training is probably around 5%, somewhere from 2% to 8%. That's under half of what the same model forgets
without it, and right on my limit, not under it.

**What happens now.** My rule said the rehearsal doesn't start if nothing passes. On Dec 28, after seeing all of
this, I changed it: both experiments start with D, and every result says it didn't pass.
[The failure rules](../experiment/FAILURE_RULES.md) have the old rule, the new one and why. The 5% limit for
opening the public run stays.

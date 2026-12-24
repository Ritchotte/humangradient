# The experiment

**Does a small model learn more facts from the questions it's least sure about than from random
ones?**

It hasn't run on the real model yet. This page says how it works, so the method is fixed before there
are results to be tempted by. [FAILURE_RULES.md](../experiment/FAILURE_RULES.md) says what would make
me stop or report a failure.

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
doesn't change over time and isn't easy to guess. That leaves 4,715. After asking the model all of
them, the script makes separate sets:

| Set | Size | What it's for |
| --- | --- | --- |
| Pool | 500, about 40% known | The questions it can pick from |
| Tuning | 200 | Choosing the training settings, once |
| Known | 300 | Things it knew well, to measure damage |
| Replay | 50 to 500 | Known facts mixed into training, scored nowhere |

The whole pool gets read by hand before it's used.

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

LoRA, rank 8, on the MLP layers, 10 passes, batches of 16. Each lesson is written eight ways with the
same short answer, and only the answer counts towards the loss. Known facts from the replay set are
mixed in. Every round starts from the original model again, for
[these reasons](fresh-adapter.md).

Two settings get tuned: the learning rate (1e-4, 3e-4, 1e-3) and the number of known facts per new one
(0, 1, 5). The winner learns at least 80% of new facts and forgets the least. Then it's frozen.

## The rehearsal

This is the evidence. The dataset's answers stand in for people.

- Three arms: its own picks, random picks, and a cheater that only picks what it really gets wrong.
  The cheater shows the most that was possible.
- 100 questions per arm, in rounds of ten, choosing again after each round.
- Ten random starts, then three more with 20% of the lessons made wrong.
- Scoring is on all 500 pool questions and the 300 known ones, in a wording training never used.
  Otherwise I'd be testing its memory of one sentence.

The result is net facts gained, own picks minus random, paired by start, with a 95% range from the t
distribution over ten starts. If that range includes zero, the answer is "no clear benefit".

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

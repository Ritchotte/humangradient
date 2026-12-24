# Why every round starts from the original model

Training uses LoRA. The original model never changes, and a small add-on learns what to adjust. After
each round I could keep training the last add-on, or start a new one on every answer so far.

I start a new one.

- **Damage doesn't pile up.** Teaching a model a few facts makes it lose others. A
  [study on a bigger model](https://arxiv.org/html/2502.14502v2) saw its general knowledge score drop
  from 0.677 to 0.615 after ten new facts with nothing else mixed in.
- **I can undo an answer.** If a bad one gets through, I train again without it.
- **It's repeatable.** The same answers, settings and code give the same key, and the seed comes from
  the lessons. That's also what makes the job queue safe to repeat.

## What it costs

Round five trains on five rounds of answers and not one, so a run takes about three times as many
steps as adding to the last one would. For 50 questions a side that's small.

It also means this isn't a model that keeps learning. It's a new small model every round, and the
site doesn't pretend otherwise.

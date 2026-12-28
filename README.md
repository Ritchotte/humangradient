# Human Gradient

A small language model finds the questions it's least sure about, asks people, and trains on the
answers they agree on. Then it shows what it learned, what it forgot and which parts of it moved.

After you answer, you see what the model said when it was asked the same thing ten times. Its ten
guesses are marbles, and they roll into the answers it gave. When two people agree, they roll to
yours, because that's what the next training will aim for.

The name comes from training. A gradient is the signal that tells a model which way to change, and
here that signal comes from people.

The question I want to answer: **do the questions it picks teach it more than random ones?** I don't
know yet. The site, the training code and the tests work, but I haven't run that experiment on the
real model. A smaller one has run: [is a confident mistake easier to fix?](experiment/CONFIDENT_MISTAKES.md)
There was no difference that matters, and that page says what's weak about the test. The site will live at
humangradient.dev, and nothing is up there yet. Everything you see when you run this uses a pretend model, and the page says so.

## Run it

You need [uv](https://docs.astral.sh/uv/), Node 22 or newer, and Docker for the database.

```bash
make demo
```

That starts Postgres, the API, the worker and the site with the pretend model. It needs no GPU and
no accounts. Open the address it prints, answer a few questions, then approve a round on the admin
page. To use your own Postgres instead of Docker, set `DATABASE_URL` first. The demo empties that
database when it starts, so give it one of its own.

`make test` runs every test and `make check` runs the style and type checks.

## How an answer becomes a trained round

```mermaid
flowchart TD
    A[The model picks its 10 least sure questions<br>Another 10 are picked at random] --> B[People answer them<br>Nobody is told which is which]
    B --> C{Do two people agree?}
    C -- yes --> D[That's the answer, right or wrong]
    C -- not after five people --> E[Dropped, but it still counts as asked]
    D --> F[I look over the round and approve it]
    E --> F
    F --> G[(The approval and a job are saved together)]
    G --> H[A worker claims the job for a limited time]
    H --> I[A fresh add-on is trained on every answer so far]
    I --> J[The model is scored on wordings it never trained on]
    J --> K[(Results and job done, saved together)]
    K --> A
```

If a worker dies, its claim runs out and another worker takes the job. Work can happen twice after a
crash, but results get saved once, because saving needs the claim to still be yours. The add-on is
stored under a hash of the answers, settings and code version, so a repeat finds the finished one.

| Folder | What's in it |
| --- | --- |
| `web/` | The site, in React and TypeScript, with the 3D view in react-three-fiber |
| `api/` | Routes, rules, and the database changes, in FastAPI and SQL |
| `worker/` | The job queue and the two kinds of jobs |
| `brain/` | The model. One interface, a pretend one and the real one |
| `experiment/` | Building the questions, tuning, the offline rehearsal, and the checks |
| `deploy/` | What runs on Modal |
| `tests/` | Rules, a real Postgres, the API, the model code, and the load test |

## What the load test broke

200 pretend people arrived at once and answered five questions each, with no time to think in
between. That's much harder than 200 real visitors.

| | First version | After the fix | With the spam limits |
| --- | --- | --- | --- |
| Requests a second | 166 | 240 | 169 |
| Next question, 95% under | 2.3 s | 1.1 s | 1.7 s |
| Results page, 95% under | 1.0 s | 0.6 s | 0.8 s |
| Errors | 0 | 0 | 0 |

The slow part was finding the next question. My query counted the people on each question again for
every question, and it did that while holding a lock everyone waits for. Counting them all once took
it from about 15 ms to 1.4 ms.

Later I gave most of that back on purpose. A security review showed that one person making up
browser ids could decide a round alone, so now every question also checks how many places your
network already has. The first try at that made 41 of 1,000 answers fail, because two people
answering the same question each waited for the other. The load test caught it.

The pretend people, the API and the database all shared one computer with four cores, so these numbers
compare two versions of the code. They don't say what a real server can do. The raw numbers are in
`results/`.

## The chart

It isn't here yet, because the real run hasn't happened. It will show net facts gained against
questions asked, for the model's own picks, for random picks, and for random picks from only the things
it gets wrong. That last one is the fair rival, because its own picks nearly always find a gap.

I wrote down [what counts as failure](experiment/FAILURE_RULES.md) before running the real model. If
its own picks teach it no better than random gaps, that's what I'll publish. The training settings didn't
pass their own test, which was learning 80 of 100 new facts and forgetting at most 5% of the old ones. I'm going
on with one of the two that came closest, and that page says what I changed and when.

## Choices and trade-offs

- **[A job queue in Postgres](docs/queue.md)** instead of a library. It's more code to look after,
  but approving a round and queueing its training can be one transaction.
- **[A fresh add-on every round](docs/fresh-adapter.md)** instead of training on top of the last one.
  It costs more GPU time, and one bad round can't spoil the next.
- **[Asking for updates every ten seconds](docs/polling.md)** instead of live connections. You wait a
  few seconds to see a change.
- **[People answer on the site](docs/answers-on-the-site.md)** and not in replies on X. Fewer people
  will bother.
- **[What I'd change for 100 times the traffic](docs/more-traffic.md)**, and why I haven't.

[docs/experiment.md](docs/experiment.md) covers the machine learning side, and
[docs/running.md](docs/running.md) covers the real model and putting it online.

## What didn't work

- Two people could finish the last two questions of a round at the same moment. Each saw the other
  question as still open, so the round waited forever. Now the rounds get locked before that check.
- I filtered out questions with words like "current" and "latest", because their answers change.
  "Who is the governor of New Jersey?" has none of those words. 57 like it had got through, so now
  there's a rule for jobs that change hands.
- Only a few questions are open at a time, so in a busy hour most visitors would have had nothing to
  answer. Now they answer questions that might get picked later, and those answers wait until then.
- "Two people agree" used to accept an answer inside a longer one. So "Paris" and "definitely not
  Paris, it is Lyon" agreed on the second one. Now the longer answer has to end the same way.
- My first real test asked 200 questions, and I'd have picked the first 200 in the file. They're sorted
  by topic, so nearly all of them were about movies.
- The model rewords each question itself, so I can score it on a sentence it never trained on. In a
  check of 60, at least ten had changed the question. Now a bigger model writes them, and then checks
  they still ask the same thing.
- The untrained model gave different answers after training than before, with the same weights. The
  likely cause is that the library switched to faster GPU code when training started. Now it can't.
- The model can't tell when it's sure and wrong. Uncertainty misses those by design, so the site
  counts them and shows a few after their round.

## Credits and license

My code is under [Apache 2.0](LICENSE). The model has open weights under Google's own terms, so I'd
call this open code and open weights, not fully open source.

- Questions come from [Mintaka](https://github.com/amazon-science/mintaka) (Sen, Aji and Saffari,
  2022), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- The model is Gemma 3 1B, provided under and subject to the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms). It isn't in this repository.
- The questions get reworded by [Qwen3 8B](https://huggingface.co/Qwen/Qwen3-8B), under Apache 2.0.
- The view inside uses
  [Gemma Scope 2](https://www.lesswrong.com/posts/YQro5LyYjDzZrBCdb/announcing-gemma-scope-2) from
  Google DeepMind, with labels from [Neuronpedia](https://www.neuronpedia.org).

[NOTICE](NOTICE) has the details.

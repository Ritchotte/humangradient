# Running the real model, and putting it online

Everything up to tune has run on the real model. No setting passed, so I froze one of the two closest, and
[the failure rules](../experiment/FAILURE_RULES.md) say why. The second experiment has run with it, and the rehearsal
hasn't. All the commands work with the pretend model.

## The real model on a Mac

It needs about 2 GB of memory for the model, so 16 GB in total should be enough. PyTorch uses the
Mac's own GPU.

1. Accept Google's terms on the `google/gemma-3-1b-it` page on Hugging Face, and make a token that can
   read it.
2. Install everything and sign in:

   ```bash
   uv sync --extra gemma --extra plot
   uv run hf auth login
   ```

3. See if it answers:

   ```bash
   uv run python -m brain.gemma "Who wrote Pride and Prejudice?"
   ```

## The experiment, in order

Each of these starts with `uv run python -m`. Anything slow saves as it goes, so the same command
carries on after a stop.

| Command | What it does |
| --- | --- |
| `experiment.build_pool download` | Gets Mintaka and checks it's the exact file I used |
| `experiment.build_pool filter` | Keeps questions with one lasting answer |
| `experiment.first_run --brain gemma` | A few minutes with 200 questions, to see if the rest is worth it |
| `experiment.baseline run --brain gemma` | Asks all 4,715 |
| `experiment.try_training --brain gemma` | Looks for training that teaches without breaking what it knew |
| `experiment.mistakes pick --brain gemma` | Sets questions aside for the second experiment |
| `experiment.reword` | Better rewordings to score with, from a bigger model |
| `experiment.more_facts ask --brain gemma` | Looks for more facts it knows, to practise on and to measure forgetting |
| `experiment.more_facts reword --brain gemma` | Rewordings for the ones that measure forgetting |
| `experiment.build_pool split --brain gemma` | Makes the sets |
| | Read the pool, list bad questions in `experiment/dropped.csv`, and split again |
| `experiment.baseline report --brain gemma` | Is the uncertainty signal at least 0.6? If not, stop here |
| `experiment.tune --brain gemma` | Tries four settings, and freezes one if it forgets little enough |
| `experiment.tune --brain gemma --closest` | Freezes version D when nothing passed, with a note that it failed |
| `experiment.rehearse --brain gemma` | 310 trainings, by far the longest step |
| `experiment.rehearse --brain gemma --wrong 0.2 --arms own` | Its own picks again, with some wrong lessons |
| `experiment.checks --brain gemma` | Holds the results against the failure rules |
| `experiment.plot --brain gemma` | Draws the chart |
| | Write about 20 easy check questions of your own in `data/checks.json`, shaped like the ones in `api/data/demo.json`. Those are public, so a script could pass them |
| `experiment.export --brain gemma` | Writes the questions for the site |
| `experiment.make_map --brain gemma` | Places the features and gets their labels. The file goes in `api/data` |

Splitting stops with a message if the model gets too few questions right. It needs about 550.

The second experiment, [is a confident mistake easier to fix?](../experiment/CONFIDENT_MISTAKES.md), only
needs the steps up to `tune`:

| Command | What it does |
| --- | --- |
| | Check the sheet that `pick` made, and put the rows in `experiment/checked_mistakes.csv` with a yes or no |
| `experiment.mistakes run --brain gemma` | 72 short trainings |
| `experiment.mistakes report --brain gemma` | Works out the result again from the saved answers |

## The same on a rented GPU

The long steps can run on [Modal](https://modal.com) instead. It reads the Hugging Face token from a
Modal secret called `huggingface`, under the name `HF_TOKEN`.

```bash
uv sync --extra deploy
uv run modal deploy deploy/modal_experiment.py    # puts the code there, nothing runs yet
uv run python deploy/start.py first_run
```

The first run takes a few minutes. It gets the questions, asks 200 of them, teaches the model ten it
got wrong, and works out what everything else would cost. Its log ends in `GO ON` or `STOP` with the
reasons:

```bash
uv run modal volume get human-gradient-results logs/first_run.txt -
```

Then the rest of the table in the same way, after another `modal deploy` if the code or `dropped.csv`
changed. `start.py` returns right away and the step keeps going without my laptop. Each step stops
after 30 minutes unless I give it more, like `--minutes 600 rehearse`. That way a mistake can't run all
night. The rehearsal gets shared out, one start per machine and at most five at a time.

To get files back:

```bash
uv run modal volume get human-gradient-data review-gemma.csv data/review-gemma.csv   # the pool, to read
uv run modal volume get human-gradient-data site-gemma.json data/site-gemma.json     # for the site
uv run modal volume get human-gradient-data brain-map-gemma.json api/data/brain-map-gemma.json
uv run modal volume get human-gradient-results / results
```

Set a spending limit in Modal first.

## Putting it online

Three free or nearly free places: Postgres on Supabase, the API and worker on Modal, and the site on
Vercel.

**1. The database.** Run the files in [api/migrations](../api/migrations) in order in the SQL editor, or
let the API do it the first time it starts. Every table has row level security on with no rules for
visitors, so Supabase's own web API can't read any of them. Use the connection string for the shared
pooler in transaction mode (port 6543). The direct one needs IPv6.

**2. A Modal secret called `human-gradient`**, with these in it:

| Name | What it is |
| --- | --- |
| `DATABASE_URL` | The pooler's connection string |
| `ADMIN_TOKEN` | The admin password, at least 20 characters |
| `IP_SECRET` | Random text for scrambling addresses, at least 20 characters |
| `SITE_ORIGIN` | The site's address, like `https://example.com` |
| `TURNSTILE_SECRET` | The bot check. Optional for the demo, needed for the public run |
| `SMTP_URL`, `ALERT_EMAIL` | Optional, for one email when a job gives up |

**3. The questions and the API.**

```bash
uv run python -m api.seed                       # with DATABASE_URL set to the online database
uv run modal deploy deploy/modal_app.py
```

**4. The site.** Make a Vercel project with `web` as its root folder. Set `VITE_API_URL` to the
address Modal printed, and `VITE_TURNSTILE_KEY` if you use the bot check. `web/vercel.json` lets the
page talk to any `modal.run` address. Change that to your own API's address.

After that, GitHub can deploy every merge that passes its tests. Set the repository variable `DEPLOY`
to `true`, and these repository secrets: `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `VERCEL_TOKEN`,
`VERCEL_ORG_ID` and `VERCEL_PROJECT_ID`.

## Opening the public run

1. Commit `results/settings-gemma.json`, `results/checks-gemma.json` and
   `api/data/brain-map-gemma.json`.
2. Load the real questions into an empty database: `python -m api.seed data/site-gemma.json`.
3. Deploy with `MODE=public BRAIN=gemma`, or set those as repository variables.
4. Press start on the admin page. It refuses unless the checks file says the model passed.

## When something goes wrong

- **A bad release:** `modal app rollback human-gradient`, and promote the last good deployment in
  Vercel.
- **A job that gave up:** the admin page shows the error and a button to try again.
- **Backups:** during a public run, a copy of the database goes to the Modal volume every day. To
  practise getting it back:

  ```bash
  uv run modal volume get human-gradient backups/2027-01-31 backups/2027-01-31
  createdb restore_practice
  DATABASE_URL=postgresql://localhost/restore_practice uv run python -m api.backup restore backups/2027-01-31
  ```

  It only restores into an empty database. Practise this before the public run opens.

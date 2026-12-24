# Why the job queue is a Postgres table

Training a round takes minutes, so it can't happen while a web request waits. Something has to
remember the job, give it to one worker, and notice if that worker dies.

## What I did

One table called `jobs`, and [about 150 lines](../worker/queue.py) around it.

- **Claiming.** `FOR UPDATE SKIP LOCKED` lets two workers look at the same time and take different
  rows. The claim lasts a minute, and the worker keeps renewing it while it's busy.
- **Finishing.** The results and "this job is done" are one transaction, and it only goes through if
  the claim is still mine. A slow worker that lost its claim saves nothing.
- **Failing.** It waits 30 seconds, then two minutes, then gives up and sends me an email.

## What else I looked at

- **A library like Procrastinate, or Modal's own queue.** At a job I'd use one. It would be less code
  and better tested than mine.
- **Redis with a worker library.** One more thing to run. Approving a round and queueing its job
  would also live in two places, so one could be saved without the other.

## What it costs

I have to look after it. It polls once a second, and it would struggle with thousands of jobs a
second. The whole public run has about two dozen.

The tests kill a worker after training and before saving, take a claim away from a slow worker, and
send two workers after one job.

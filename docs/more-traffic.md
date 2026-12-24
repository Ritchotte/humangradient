# What I'd change for 100 times the traffic

The load test had 200 people at once on one computer. For 20,000 I'd change these, in this order.

1. **The door everyone queues at.** Handing out a question takes a lock, one person at a time, so a
   question never goes to more people than it should. It takes a few milliseconds each time, so
   that's a ceiling of a couple of hundred a second. I'd hand out questions in small batches, or split
   them into groups with a lock each.
2. **The results file.** I'd put it behind a CDN with the same ten second lifetime, so most requests
   never reach the API.
3. **Counting.** The number of answers and people gets counted from scratch every time. I'd keep
   running totals.
4. **Connections.** More copies of the API means more connections, so I'd move to a paid database plan
   before anything else ran out.
5. **Approving by hand.** Every round gets read by a person. That's fine for ten rounds and impossible for a
   thousand. I'd need a second person and a way to flag only the odd ones.

I haven't done any of it. A few hundred people don't need it, and each one adds something that can
break.

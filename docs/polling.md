# Why there are no live connections

The results page could hold a WebSocket open and get told about every answer. Instead it asks for one
small file every ten seconds, and stops asking when the tab is hidden.

- **Everyone reads the same thing.** The API builds that file at most once every ten seconds, however
  many people are watching. One slow query serves them all.
- **There's nothing to reconnect.** If a request fails, the next one comes in ten seconds.
- **The limits are kinder.** Supabase's free plan stops at 200 live connections at once.

Training happens in rounds that take minutes, so a ten second delay changes nothing about what people
see.

## What it costs

Answers don't tick up the moment someone presses the button. And an open tab keeps asking, which
keeps the API awake and costs a little. If I ever show something that changes every second, this is
the wrong choice.

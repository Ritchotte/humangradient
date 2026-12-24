import { type FormEvent, useEffect, useRef, useState } from 'react'
import type { PageProps } from './App.tsx'
import { ApiError, call, messageOf } from './api.ts'
import DotMatrix from './DotMatrix.tsx'
import Lesson from './Lesson.tsx'
import Turnstile from './Turnstile.tsx'
import type { NextQuestion, Question } from './types.ts'

const SITTING = 5
const MAX_LENGTH = 60

export default function Answer({ snapshot }: PageProps) {
  // undefined while loading, null when there's nothing left to ask
  const [question, setQuestion] = useState<Question | null | undefined>(undefined)
  const [text, setText] = useState('')
  const [given, setGiven] = useState(0)
  const [thanked, setThanked] = useState(false)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [human, setHuman] = useState('')
  const [tries, setTries] = useState(0)
  const [pulse, setPulse] = useState(0)
  const box = useRef<HTMLInputElement>(null)

  async function next() {
    try {
      const reply = await call<NextQuestion>('/next-question')
      setMessage('')
      setQuestion(reply.question)
      setText('')
    } catch (error) {
      setMessage(messageOf(error))
    }
  }

  useEffect(() => {
    void next()
  }, [])

  useEffect(() => {
    // Not on the first question. On a phone the keyboard would cover it.
    if (question && given > 0) box.current?.focus()
  }, [question, given])

  async function send(body: { text: string } | { dont_know: true }) {
    if (busy || !question) return
    setBusy(true)
    try {
      await call('/answers', { body: { question_id: question.id, turnstile: human, ...body } })
      setGiven(given + 1)
      setPulse(pulse + 1)
      await next()
    } catch (error) {
      // 409 means the question timed out, so get another one.
      if (error instanceof ApiError && error.status === 409) await next()
      setMessage(messageOf(error))
    } finally {
      setTries(tries + 1) // the bot check only works once, so it needs a new one
      setBusy(false)
    }
  }

  function submit(event: FormEvent) {
    event.preventDefault()
    if (text.trim()) {
      void send({ text })
    } else {
      setMessage("Type an answer, or press I don't know.")
      box.current?.focus()
    }
  }

  const resting = question === null
  const thanking = given >= SITTING && !thanked && !resting

  return (
    <section className="ask">
      <DotMatrix mood={resting ? 'rest' : thanking ? 'thanks' : 'ask'} pulse={pulse} />
      <div className="words">
        {resting ? (
          <>
            <h1>I'm out of questions for now</h1>
            <p>
              You've answered everything I can ask you today, or I'm busy learning from the last
              round. Come back a bit later.
            </p>
            <div className="buttons">
              <a className="button" href="#big">
                Try a big question
              </a>
              <a className="button quiet" href="#results">
                See the results
              </a>
            </div>
          </>
        ) : thanking ? (
          <>
            <h1>That's five. Thank you!</h1>
            {snapshot?.lessons[0] ? (
              <>
                <p>Here's the last thing I learned from people like you.</p>
                <Lesson lesson={snapshot.lessons[0]} isPretend={snapshot.brain === 'fake'} />
              </>
            ) : (
              <p>
                Once enough people agree and the answers have been looked over, I get trained on
                them. Then the results page shows whether it worked.
              </p>
            )}
            <div className="buttons">
              <button type="button" onClick={() => setThanked(true)}>
                Answer more
              </button>
              <a className="button quiet" href="#results">
                See the results
              </a>
            </div>
          </>
        ) : question ? (
          <form onSubmit={submit}>
            <p className="lead">
              I'm a small AI model. Most models learn from data. I learn from you.
            </p>
            <h1 aria-live="polite">{question.text}</h1>
            <label htmlFor="answer">Your answer</label>
            <div className="field">
              <input
                id="answer"
                ref={box}
                value={text}
                onChange={(event) => {
                  setText(event.target.value)
                  setPulse(pulse + 1)
                }}
                maxLength={MAX_LENGTH}
                autoComplete="off"
                enterKeyHint="send"
                aria-describedby="message"
              />
              <span aria-hidden="true">
                {text.length}/{MAX_LENGTH}
              </span>
            </div>
            <p id="message" role="alert">
              {message}
            </p>
            <Turnstile key={tries} onToken={setHuman} />
            <div className="buttons">
              <button disabled={busy}>{busy ? 'Sending…' : 'Teach me'}</button>
              <button
                type="button"
                className="quiet"
                disabled={busy}
                onClick={() => send({ dont_know: true })}
              >
                I don't know
              </button>
            </div>
            <p className="count">
              {given < SITTING && (
                <span
                  className="steps"
                  role="img"
                  aria-label={`Question ${given + 1} of ${SITTING}`}
                >
                  {Array.from({ length: SITTING }, (_, i) => (
                    <i key={i} className={i < given ? 'done' : i === given ? 'now' : ''} />
                  ))}
                </span>
              )}
              No personal details, please.
            </p>
          </form>
        ) : message ? (
          <>
            <h1>{message}</h1>
            <div className="buttons">
              <button type="button" onClick={next}>
                Try again
              </button>
            </div>
          </>
        ) : (
          <h1>Thinking of a question…</h1>
        )}
      </div>
    </section>
  )
}

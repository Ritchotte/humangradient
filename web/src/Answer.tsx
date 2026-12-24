import { type FormEvent, type ReactNode, useEffect, useRef, useState } from 'react'
import type { PageProps } from './App.tsx'
import { ApiError, call, messageOf } from './api.ts'
import Landscape from './Landscape.tsx'
import Lesson from './Lesson.tsx'
import Turnstile from './Turnstile.tsx'
import type { NextQuestion, Question, Seen } from './types.ts'

const SITTING = 5
const MAX_LENGTH = 60

interface Given extends Seen {
  mine: string
}

export default function Answer({ snapshot }: PageProps) {
  // undefined while loading, null when there's nothing left to ask
  const [question, setQuestion] = useState<Question | null | undefined>(undefined)
  const [text, setText] = useState('')
  const [given, setGiven] = useState<Given | null>(null)
  const [count, setCount] = useState(0)
  const [thanked, setThanked] = useState(false)
  const [message, setMessage] = useState('')
  const [busy, setBusy] = useState(false)
  const [human, setHuman] = useState('')
  const [tries, setTries] = useState(0)
  const [pulse, setPulse] = useState(0)
  const box = useRef<HTMLInputElement>(null)
  const onward = useRef<HTMLButtonElement>(null)

  async function next() {
    try {
      const reply = await call<NextQuestion>('/next-question')
      setMessage('')
      setQuestion(reply.question)
      setGiven(null)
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
    if (question && count > 0) box.current?.focus()
  }, [question, count])

  useEffect(() => {
    if (given) onward.current?.focus({ preventScroll: true })
  }, [given])

  async function send(body: { text: string } | { dont_know: true }) {
    if (busy || !question) return
    setBusy(true)
    try {
      const seen = await call<Seen>('/answers', {
        body: { question_id: question.id, turnstile: human, ...body },
      })
      setGiven({ ...seen, mine: 'text' in body ? body.text.trim() : '' })
      setCount(count + 1)
      setMessage('')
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

  const thanking = count >= SITTING && !thanked && !given && question !== null
  const mood = given ? 'reveal' : thanking ? 'thanks' : question === null ? 'rest' : 'ask'

  return (
    <section className={`ask ${mood}`}>
      <Landscape
        mood={mood}
        guesses={given?.tries}
        mine={given?.mine}
        agreed={given ? given.with_you > 0 : false}
        pulse={pulse}
      />
      <div className="words">
        {given && question ? (
          <Reveal question={question.text} given={given} isPretend={snapshot?.brain === 'fake'}>
            <button ref={onward} type="button" onClick={next}>
              {count === SITTING && !thanked ? "That's five" : 'Next question'}
            </button>
            <Steps count={count} />
          </Reveal>
        ) : question === null ? (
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
              <a className="button quiet" href="#brain">
                See what moved inside
              </a>
            </div>
          </>
        ) : question ? (
          <form onSubmit={submit}>
            <p className="lead">
              I'm a small AI model. Most models learn from data. I learn from you.
            </p>
            <h1 aria-live="polite">{question.text}</h1>
            <div className="field">
              <input
                id="answer"
                aria-label="Your answer"
                ref={box}
                value={text}
                onChange={(event) => {
                  setText(event.target.value)
                  setPulse(pulse + 1)
                }}
                placeholder="Teach me"
                maxLength={MAX_LENGTH}
                autoComplete="off"
                enterKeyHint="send"
                aria-describedby="message"
              />
              <button disabled={busy}>{busy ? 'Sending' : 'Teach'}</button>
            </div>
            <div className="under">
              <button
                type="button"
                className="plain"
                disabled={busy}
                onClick={() => send({ dont_know: true })}
              >
                I don't know
              </button>
              <Steps count={count} />
            </div>
            <p id="message" role="alert">
              {message}
            </p>
            <Turnstile key={tries} onToken={setHuman} />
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

interface RevealProps {
  question: string
  given: Given
  isPretend: boolean
  children: ReactNode
}

/** What it said itself, next to what you just told it. */
function Reveal({ question, given: { mine, tries, with_you }, isPretend, children }: RevealProps) {
  const only = tries.length === 1 && tries[0]
  return (
    <div role="status">
      <p className="lead">{question}</p>
      <h1>{mine ? `You say ${mine}.` : only ? "You don't know." : "You don't know either."}</h1>
      <p>
        {only
          ? `I said ${only.text} ten times out of ten.`
          : tries.length > 0 &&
            `I was asked ten times and gave ${tries.length} different answers.`}{' '}
        {mine &&
          (with_you > 0
            ? 'Someone else says the same as you, so it can go in my next lesson.'
            : 'One more person has to say the same before I learn it.')}
      </p>
      <ul className="unseen">
        {tries.map((guess) => (
          <li key={guess.text}>
            {guess.text}, {guess.times} of 10
          </li>
        ))}
      </ul>
      {isPretend && <p className="small">I'm a stand-in for now, so my ten tries are made up.</p>}
      <div className="buttons">{children}</div>
    </div>
  )
}

function Steps({ count }: { count: number }) {
  if (count > SITTING) return null
  return (
    <span className="steps" role="img" aria-label={`${count} of ${SITTING} answered`}>
      {Array.from({ length: SITTING }, (_, i) => (
        <i key={i} className={i < count ? 'done' : ''} />
      ))}
    </span>
  )
}

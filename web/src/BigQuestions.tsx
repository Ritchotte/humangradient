import { useEffect, useState } from 'react'
import type { PageProps } from './App.tsx'
import { call, messageOf } from './api.ts'
import type { BigQuestion as BigQuestionData, Split } from './types.ts'

export default function BigQuestions({ snapshot }: PageProps) {
  const [questions, setQuestions] = useState<BigQuestionData[]>([])
  const [message, setMessage] = useState('Loading…')

  useEffect(() => {
    call<BigQuestionData[]>('/big-questions').then(
      (rows) => {
        setQuestions(rows)
        setMessage('')
      },
      (error: unknown) => setMessage(messageOf(error)),
    )
  }, [])

  return (
    <>
      <div className="wide opening">
        <h1>Questions with no right answer</h1>
        <p className="intro">
          Pick what's closest to what you think. Then you'll see how other people split, next to
          what the model said when it was asked 100 times. It doesn't train on any of these.
        </p>
      </div>
      {message && <p className="wide">{message}</p>}
      {questions.map((question) => (
        <BigQuestion key={question.id} question={question} isPretend={snapshot?.brain === 'fake'} />
      ))}
    </>
  )
}

function BigQuestion({ question, isPretend }: { question: BigQuestionData; isPretend: boolean }) {
  const [split, setSplit] = useState<Split | null>(null)
  const [mine, setMine] = useState<number | null>(null)
  const [message, setMessage] = useState('')

  async function pick(choice: number) {
    setMine(choice)
    try {
      setSplit(await call<Split>('/big-answers', { body: { question_id: question.id, choice } }))
    } catch (error) {
      setMine(null)
      setMessage(messageOf(error))
    }
  }

  const people = split ? split.people.reduce((a, b) => a + b, 0) : 0

  return (
    <section className="big">
      <div className="wide">
        <h2>{question.text}</h2>
        <div>
          {split && (
            <p className="key">
              <span>
                <i className="people" /> {people} {people === 1 ? 'person' : 'people'}
              </span>
              <span>
                <i className="own" /> The model, 100 tries{isPretend && ' (made up)'}
              </span>
            </p>
          )}
          <ul>
            {question.choices.map((choice, i) => (
              <li key={choice}>
                {split ? (
                  <>
                    <span>
                      {choice}
                      {i === mine && <strong> (you)</strong>}
                    </span>
                    <Bar kind="people" share={Math.round((100 * split.people[i]!) / people)} />
                    <Bar kind="own" share={split.model[i]!} />
                  </>
                ) : (
                  <button className="choice" disabled={mine !== null} onClick={() => pick(i)}>
                    {choice}
                  </button>
                )}
              </li>
            ))}
          </ul>
          <p role="alert">{message}</p>
        </div>
      </div>
    </section>
  )
}

function Bar({ kind, share }: { kind: string; share: number }) {
  return (
    <span className="bar">
      <i className={kind} style={{ width: `${share * 0.8}%` }} />
      {share}%
    </span>
  )
}

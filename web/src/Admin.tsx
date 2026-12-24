import { type FormEvent, useEffect, useState } from 'react'
import { call, messageOf } from './api.ts'
import type { AdminState, ReviewQuestion } from './types.ts'

function savedPassword(): string {
  try {
    return sessionStorage.getItem('admin') ?? ''
  } catch {
    return ''
  }
}

export default function Admin() {
  const [token, setToken] = useState(savedPassword)
  const [state, setState] = useState<AdminState | null>(null)
  const [message, setMessage] = useState('')
  const [typed, setTyped] = useState('')

  async function load(password: string) {
    try {
      const fresh = await call<AdminState>('/admin/state', { token: password })
      setState(fresh)
      setToken(password)
      sessionStorage.setItem('admin', password)
      setMessage('')
    } catch (error) {
      setMessage(messageOf(error))
    }
  }

  useEffect(() => {
    if (!token) return
    void load(token)
    const timer = setInterval(() => load(token), 5000)
    return () => clearInterval(timer)
  }, [token])

  async function act(path: string, body: object = {}) {
    try {
      await call(path, { token, body })
      await load(token)
    } catch (error) {
      setMessage(messageOf(error))
    }
  }

  function goIn(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    void load(typed)
  }

  if (!state) {
    return (
      <form className="wide opening login" onSubmit={goIn}>
        <h1>Admin</h1>
        <label htmlFor="password">Password</label>
        <div className="field">
          <input
            id="password"
            type="password"
            autoComplete="current-password"
            value={typed}
            onChange={(event) => setTyped(event.target.value)}
          />
        </div>
        <p role="alert">{message}</p>
        <button>Go in</button>
      </form>
    )
  }

  const reviews = state.rounds.filter((r) => r.status === 'review')
  const waiting = state.jobs.filter((j) => j.state === 'ready')
  const lastError = state.jobs.find((j) => j.error)?.error

  return (
    <div className="wide opening">
      <h1>
        {reviews.length
          ? `${reviews.length} ${reviews.length === 1 ? 'round' : 'rounds'} to check`
          : 'Nothing to check'}
      </h1>
      <p role="alert">{message}</p>
      {state.rounds.length === 0 && (
        <button onClick={() => act('/admin/start')}>Start the {state.mode} run</button>
      )}

      {reviews.map((round) => (
        <Review
          key={round.id}
          title={`Round ${round.number}, side ${round.arm === 'own' ? 'A' : 'B'}`}
          questions={state.review.filter((q) => q.round_id === round.id)}
          approve={(reject) => act(`/admin/rounds/${round.id}/approve`, { reject })}
        />
      ))}

      <h2>Jobs</h2>
      <p>
        {waiting.length} waiting
        {waiting.length > 0 && `, the oldest for ${Math.max(...waiting.map((j) => j.age))} seconds`}
        . Spent in the last day: ${state.spent_today.toFixed(2)}.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Job</th>
              <th>Round</th>
              <th>State</th>
              <th>Tries</th>
              <th>Seconds</th>
              <td />
            </tr>
          </thead>
          <tbody>
            {state.jobs.map((job) => (
              <tr key={job.id}>
                <td>
                  {job.id} {job.kind}
                </td>
                <td>{job.round_id}</td>
                <td>{job.state === 'dead' ? 'gave up' : job.state}</td>
                <td>{job.attempts}</td>
                <td>{job.seconds}</td>
                <td>
                  {job.state === 'dead' && (
                    <button className="quiet" onClick={() => act(`/admin/jobs/${job.id}/retry`)}>
                      Try again
                    </button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {lastError && (
        <details>
          <summary>Last error</summary>
          <pre>{lastError}</pre>
        </details>
      )}
    </div>
  )
}

interface ReviewProps {
  title: string
  questions: ReviewQuestion[]
  approve: (reject: string[]) => Promise<void>
}

function Review({ title, questions, approve }: ReviewProps) {
  const [reject, setReject] = useState<string[]>([])
  const [busy, setBusy] = useState(false)

  function toggle(id: string) {
    setReject(reject.includes(id) ? reject.filter((r) => r !== id) : [...reject, id])
  }

  async function train() {
    setBusy(true)
    await approve(reject)
    setBusy(false)
  }

  const kept = questions.filter((q) => q.status === 'agreed' && !reject.includes(q.id)).length

  return (
    <section className="review">
      <h2>{title}</h2>
      <p>Untick anything that isn't a fair answer. The right answers aren't shown on purpose.</p>
      {questions.map((q) => (
        <label key={q.id} className={q.status}>
          <input
            type="checkbox"
            disabled={q.status !== 'agreed'}
            checked={q.status === 'agreed' && !reject.includes(q.id)}
            onChange={() => toggle(q.id)}
          />
          <span>
            {q.text}
            <strong>{q.answer ?? 'Nobody agreed, so it was dropped'}</strong>
            <small>Everyone said: {q.answers.map((a) => a || "I don't know").join(', ')}</small>
          </span>
        </label>
      ))}
      <button disabled={busy} onClick={train}>
        Train on {kept} {kept === 1 ? 'answer' : 'answers'}
      </button>
    </section>
  )
}

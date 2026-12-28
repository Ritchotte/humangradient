import type { PageProps } from './App.tsx'
import Chart from './Chart.tsx'
import Lesson from './Lesson.tsx'
import type { Arm, Checks, RoundStatus, Snapshot } from './types.ts'

const STATUS: Record<RoundStatus, string> = {
  choosing: 'choosing questions',
  collecting: 'asking people',
  review: 'waiting for me to check it',
  training: 'training',
  done: 'done',
  failed: 'stuck, I have to look at it',
}

const RULES = [
  {
    question: 'Can uncertainty tell what it knows?',
    fails: 'Below 0.6, where 0.5 is a coin flip',
    then: "Fix that first. The public run doesn't open.",
  },
  {
    question: 'Did training break things?',
    fails: 'It loses more facts than it gains, or over 5% of what it knew well',
    then: "Fix the training. The public run doesn't open.",
  },
  {
    question: 'Do its own picks beat random ones?',
    fails: 'The 95% range over 10 repeats includes zero',
    then: 'Publish "no clear benefit".',
  },
  {
    question: 'Were people right?',
    fails: 'Under 80% of agreed answers are right',
    then: "Report it, and don't blame the model.",
  },
]

export default function Results({ snapshot, error }: PageProps) {
  if (!snapshot) return <p className="wide">{error ?? 'Loading the results…'}</p>

  const isPretend = snapshot.brain === 'fake'
  const active = snapshot.rounds.filter((r) => r.status !== 'done')
  const own = newest(snapshot, 'own')
  const random = newest(snapshot, 'random')
  const trained = own && random && Math.max(own.number, random.number) > 0
  // Both sides can ask the same question. Once is enough here.
  const lessons = snapshot.lessons.filter(
    (lesson, i, all) => all.findIndex((other) => other.text === lesson.text) === i,
  )

  return (
    <>
      <div className="wide opening">
        <h1>Do the questions it picks teach it more than random ones?</h1>
        <p className="intro">
          Half the questions are the ones the model was least sure about. The other half are random.
          Both go to the same people, and nobody is told which is which.
          {isPretend && ' The model here is a stand-in, so this only shows how it will work.'}
        </p>
      </div>

      {trained ? (
        <div className="wide race">
          <div className="totals">
            <dl>
              <div className="own">
                <dt>Its own picks</dt>
                <dd>{signed(own.gained - own.lost)}</dd>
              </div>
              <div className="random">
                <dt>Random picks</dt>
                <dd>{signed(random.gained - random.lost)}</dd>
              </div>
            </dl>
            <p>Facts gained, minus facts lost</p>
          </div>
          <Chart
            progress={snapshot.progress}
            most={snapshot.round_size * snapshot.rounds_per_side}
          />
        </div>
      ) : (
        <p className="wide empty">The chart starts when the first round has been trained.</p>
      )}

      <div className="band">
        <dl className="wide figures">
          <div>
            <dt>Answers from people</dt>
            <dd>{snapshot.answers}</dd>
          </div>
          <div>
            <dt>People</dt>
            <dd>{snapshot.people}</dd>
          </div>
          <div>
            <dt>Agreed answers that were right</dt>
            <dd>
              {snapshot.crowd.right}
              <small>/{snapshot.crowd.total}</small>
            </dd>
          </div>
          <div>
            <dt>Things it knew well and lost</dt>
            <dd>
              {trained ? Math.max(own.known_lost, random.known_lost) : 0}
              <small>/{own?.known_total ?? 0}</small>
            </dd>
          </div>
        </dl>
      </div>

      {snapshot.checks && !snapshot.checks.may_open && <DidNotPass checks={snapshot.checks} />}
      {snapshot.checks?.careful && (
        <section className="wide">
          <h2>Before you trust these</h2>
          <p>{snapshot.checks.careful}</p>
        </section>
      )}

      {active.length > 0 && (
        <section className="wide">
          <h2>Happening now</h2>
          {active.map((r) => (
            <div className="round" key={r.id}>
              <span>
                Round {r.number}, {STATUS[r.status]}
              </span>
              <span className="steps" aria-hidden="true">
                {Array.from({ length: r.questions }, (_, i) => (
                  <i key={i} className={i < r.settled ? 'done' : ''} />
                ))}
              </span>
              <span>
                {r.questions ? `${r.settled} of ${r.questions} questions settled` : 'Getting ready'}
              </span>
            </div>
          ))}
        </section>
      )}

      {lessons.length > 0 && (
        <section className="wide">
          <h2>What it learned</h2>
          {isPretend && <p>The before and after counts are pretend, because the model is.</p>}
          {lessons.slice(0, 8).map((lesson) => (
            <Lesson key={lesson.text} lesson={lesson} />
          ))}
        </section>
      )}

      {snapshot.sure_and_wrong.examples.length > 0 && (
        <section className="wide">
          <h2>What it was sure about and got wrong</h2>
          <p>
            It picks questions by how much its answers change. When it gives the same wrong answer
            every time, it doesn't notice. That was the case for {snapshot.sure_and_wrong.total} of
            its questions{isPretend && ', all pretend'}.
          </p>
          <ul className="taught">
            {snapshot.sure_and_wrong.examples.map((example) => (
              <li key={example.id}>
                {example.text}
                <strong>
                  It said {example.model_answer}. People said {example.answer}.
                </strong>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="wide">
        <h2>What counts as failure</h2>
        <p>I wrote these down before running the real model, so I can't move them later.</p>
        <ol className="rules">
          {RULES.map((rule) => (
            <li key={rule.question}>
              <h3>{rule.question}</h3>
              <p>
                <span>Fails if</span> {rule.fails}
              </p>
              <p>
                <span>Then</span> {rule.then}
              </p>
            </li>
          ))}
        </ol>
        <p>
          A win would mean the model knows what it doesn't know, so it wastes less of people's time.
          It wouldn't mean the model got smarter in general.
        </p>
      </section>
    </>
  )
}

function DidNotPass({ checks: { signal, damage } }: { checks: Checks }) {
  return (
    <section className="wide">
      <h2>The model didn't pass, and here's why</h2>
      {!signal.passes && (
        <p>
          Uncertainty has to tell what it knows from what it doesn't with a score of at least{' '}
          {signal.limit}. It got {signal.quality}.
        </p>
      )}
      {!damage.passes && (
        <p>
          In the rehearsal it gained {damage.gained} facts and lost {damage.lost}, and forgot{' '}
          {Math.round(damage.known_lost_share * 100)}% of what it knew well.
        </p>
      )}
      <p>So the public run is closed until that's fixed.</p>
    </section>
  )
}

function newest(snapshot: Snapshot, arm: Arm) {
  return snapshot.progress.filter((p) => p.arm === arm).at(-1)
}

function signed(net: number): string {
  return net > 0 ? `+${net}` : String(net)
}

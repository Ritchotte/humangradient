import type { Lesson as LessonData } from './types.ts'

const TRIES = 20

/** Counts and not a mystery percentage: the question asked 20 times, before and after. */
export default function Lesson({ lesson, isPretend }: { lesson: LessonData; isPretend?: boolean }) {
  return (
    <article className="lesson">
      <div>
        <h3>{lesson.text}</h3>
        <p>
          {lesson.people} of you answered. You agreed on <strong>{lesson.answer}</strong>
        </p>
      </div>
      <Tries label="Before" right={lesson.before} />
      <Tries isAfter label="After" right={lesson.after} />
      {isPretend && <p className="small">Pretend model, so these counts are pretend too.</p>}
    </article>
  )
}

function Tries({ label, right, isAfter }: { label: string; right: number; isAfter?: boolean }) {
  return (
    <div className={isAfter ? 'tries after' : 'tries'}>
      <span>{label}</span>
      <span className="score">
        {right}
        <small>/{TRIES} right</small>
      </span>
      <span className="dots" aria-hidden="true">
        {Array.from({ length: TRIES }, (_, i) => (
          <i key={i} className={i < right ? 'on' : ''} />
        ))}
      </span>
    </div>
  )
}

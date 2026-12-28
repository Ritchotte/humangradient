export type Arm = 'own' | 'random'

export interface Question {
  id: string
  text: string
  category: string
}

export interface NextQuestion {
  question: Question | null
  answered_today: number
  limit: number
}

/** One thing the model said, and how many of its ten tries it said it. */
export interface Guess {
  text: string
  times: number
}

/** What you get back for an answer. */
export interface Seen {
  answered_today: number
  tries: Guess[]
  with_you: number
}

export type RoundStatus = 'choosing' | 'collecting' | 'review' | 'training' | 'done' | 'failed'

export interface Round {
  id: number
  /** Only known once the round is done, so nobody can tell while answering. */
  arm: Arm | null
  number: number
  status: RoundStatus
  done_at: string | null
  questions: number
  settled: number
}

export interface Progress {
  arm: Arm
  number: number
  gained: number
  lost: number
  known_lost: number
  known_total: number
  asked: number
}

export interface Lesson {
  text: string
  category: string
  answer: string
  arm: Arm
  number: number
  before: number
  after: number
  people: number
}

/** The same answer ten times out of ten, and not the right one. */
export interface SureAndWrong {
  id: string
  text: string
  model_answer: string
  answer: string
}

/** What experiment/checks.py wrote down about the real model. */
export interface Checks {
  may_open: boolean
  /** Set when the training settings behind it didn't pass tuning. */
  careful?: string
  signal: { quality: number; limit: number; passes: boolean }
  damage: { gained: number; lost: number; known_lost_share: number; passes: boolean }
}

export interface Snapshot {
  mode: 'demo' | 'public'
  brain: 'fake' | 'gemma'
  answers: number
  people: number
  round_size: number
  rounds_per_side: number
  rounds: Round[]
  progress: Progress[]
  lessons: Lesson[]
  crowd: { right: number; total: number }
  sure_and_wrong: { total: number; examples: SureAndWrong[] }
  checks: Checks | null
}

export interface Moved {
  layer: number
  id: number
  change: number
  control: number
}

export interface BrainRound {
  id: number
  arm: Arm
  number: number
  moved: Moved[]
  lessons: { text: string; answer: string }[]
}

export interface Feature {
  layer: number
  id: number
  x: number
  y: number
  z: number
  label: string
}

export interface BigQuestion {
  id: string
  text: string
  choices: string[]
}

export interface Split {
  people: number[]
  model: number[]
}

export interface Job {
  id: number
  round_id: number
  kind: string
  state: 'ready' | 'running' | 'done' | 'dead'
  attempts: number
  error: string | null
  seconds: number
  age: number
}

export interface ReviewQuestion {
  round_id: number
  id: string
  text: string
  status: 'open' | 'agreed' | 'dropped'
  answer: string | null
  answers: string[]
}

export interface AdminState {
  mode: string
  rounds: Pick<Round, 'id' | 'arm' | 'number' | 'status'>[]
  review: ReviewQuestion[]
  jobs: Job[]
  spent_today: number
}

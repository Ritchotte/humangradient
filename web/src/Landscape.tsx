import { useEffect, useRef } from 'react'
import type { Guess } from './types.ts'

export type Mood = 'ask' | 'reveal' | 'thanks' | 'rest'

interface Props {
  mood: Mood
  /** What it said in ten tries. Only known once you've answered. */
  guesses?: Guess[]
  /** Your answer, if you gave one. */
  mine?: string
  /** Someone else said the same, so every marble rolls over to your answer. */
  agreed?: boolean
  /** Goes up by one for every keystroke. Each one sends a wave over the ground. */
  pulse: number
}

const MARBLES = 10
const BUMP = 0.09 // closer than this and two marbles push each other away
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches

// Places on the ground: x from left (-1) to right (1), and y from the front (0)
// to the back (1).
const MINE = { x: 0, y: 0.2 }
const WELLS = [
  { x: 0.42, y: 0.5 },
  { x: -0.44, y: 0.46 },
  { x: 0.02, y: 0.7 },
  { x: 0.74, y: 0.24 },
  { x: -0.76, y: 0.2 },
  { x: -0.3, y: 0.86 },
  { x: 0.52, y: 0.88 },
]
// Two eyes and a mouth.
const SMILE = [
  { x: -0.1, y: 0.76 },
  { x: 0.34, y: 0.76 },
  ...Array.from({ length: 8 }, (_, i) => {
    const turn = Math.PI * (0.1 + (0.8 * i) / 7)
    return { x: 0.12 - 0.44 * Math.cos(turn), y: 0.48 - 0.32 * Math.sin(turn) }
  }),
]

const INK = '#07040f'

/** Drawn once and then copied, because blurring ten glows every frame is slow. */
const MARBLE = document.createElement('canvas')
{
  const size = (MARBLE.width = MARBLE.height = 192)
  const draw = MARBLE.getContext('2d')!
  const middle = size / 2
  const r = size / 6
  const glow = draw.createRadialGradient(middle, middle, r * 0.8, middle, middle, middle)
  glow.addColorStop(0, '#8f6bffb0')
  glow.addColorStop(0.4, '#8f6bff30')
  glow.addColorStop(1, '#8f6bff00')
  draw.fillStyle = glow
  draw.fillRect(0, 0, size, size)
  const ball = draw.createRadialGradient(middle - r * 0.4, middle - r * 0.45, 2, middle, middle, r)
  ball.addColorStop(0, '#ffffff')
  ball.addColorStop(0.4, '#d9ccff')
  ball.addColorStop(1, '#7343f5')
  draw.fillStyle = ball
  draw.beginPath()
  draw.arc(middle, middle, r, 0, 7)
  draw.fill()
}

interface Marble {
  x: number
  y: number
  vx: number
  vy: number
}

interface Well {
  times?: number
  x: number
  y: number
  depth: number
  mine: boolean
}

export default function Landscape({ mood, guesses, mine, agreed, pulse }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const labels = useRef<(HTMLSpanElement | null)[]>([])
  const waves = useRef<number[]>([])
  // For people who turn motion off: everything already where it ends up.
  const settled = useRef(() => {})
  const shown = (guesses ?? []).slice(0, WELLS.length)

  // The drawing loop runs outside React, so it reads the latest props from here.
  const scene = useRef({ mood, wells: [] as Well[], homes: [] as number[] })
  useEffect(() => {
    const wells: Well[] = []
    const homes: number[] = []
    if (mood === 'reveal') {
      shown.forEach((guess, i) => {
        wells.push({
          ...WELLS[i]!,
          depth: 0.14 + 0.022 * guess.times,
          mine: false,
          times: guess.times,
        })
        for (let n = 0; n < guess.times; n++) homes.push(agreed ? shown.length : i)
      })
      if (mine) wells.push({ ...MINE, depth: agreed ? 0.48 : 0.26, mine: true })
    }
    if (mood === 'rest') wells.push({ x: 0, y: 0.45, depth: 0.5, mine: false })
    scene.current = { mood, wells, homes }
    waves.current.push(performance.now())
    if (calm) settled.current()
    // eslint-disable-next-line react-hooks/exhaustive-deps -- shown is guesses, cut short
  }, [mood, guesses, mine, agreed])

  useEffect(() => {
    if (pulse) waves.current.push(performance.now())
  }, [pulse])

  useEffect(() => {
    const board = canvas.current!
    const draw = board.getContext('2d')!
    const marbles: Marble[] = Array.from({ length: MARBLES }, (_, i) => ({
      x: -0.7 + (1.4 * i) / (MARBLES - 1),
      y: 0.35 + 0.3 * Math.sin(i * 2.4),
      vx: 0,
      vy: 0,
    }))
    const wells = [...WELLS, MINE].map((spot) => ({ ...spot, depth: 0, mine: spot === MINE }))
    wells.push({ x: 0, y: 0.45, depth: 0, mine: false })
    let rough = 1 // hills shrink when the marbles have something to show you
    let frame = 0
    let width = 0
    let height = 0

    function resize() {
      width = board.clientWidth
      const ratio = Math.min(devicePixelRatio, width < 600 ? 2 : 1.5)
      height = board.clientHeight
      board.width = width * ratio
      board.height = height * ratio
      draw.setTransform(ratio, 0, 0, ratio, 0, 0)
      if (calm) settle()
    }

    /** How high the ground is at this spot. */
    function ground(x: number, y: number, now: number): number {
      const t = calm ? 0 : now / 1000
      let h =
        0.09 * Math.sin(2.6 * x + 0.5 * t + 1.5 * y) +
        0.07 * Math.sin(5.1 * x - 0.37 * t - 3.2 * y + 1) +
        0.05 * Math.sin(8.3 * x + 6.1 * y + 0.61 * t)
      h *= (0.6 + 0.9 * y) * rough
      for (const well of wells) {
        if (well.depth < 0.005) continue
        const away = ((x - well.x) * 1.15) ** 2 + ((y - well.y) * 1.5) ** 2
        h -= well.depth * Math.exp(-away / 0.032)
      }
      for (const start of waves.current) {
        const age = (now - start) / 1000
        const away = Math.hypot(x - MINE.x, (y + 0.1) * 1.3) - age * 1.5
        h += 0.06 * Math.exp(-age * 1.6) * Math.exp(-((away / 0.09) ** 2))
      }
      return h
    }

    /** Where a spot on the ground lands on the screen, and how big things are there. */
    function place(x: number, y: number, h: number) {
      const far = 1 + 1.25 * y
      // On a wide screen the marbles stay on the right, clear of the words.
      const middle = width < 900 ? width / 2 : width * 0.66
      const wide = width < 900 ? Math.max(width * 0.62, 300) : width * 0.42
      return {
        x: middle + (x * wide) / far ** 0.85,
        y: height * 0.08 + ((1.2 - h) * height * 0.66) / far ** 1.7,
        size: 1 / far,
      }
    }

    /** From the left edge of the screen (0) to the right (1), as a place on the ground. */
    function across(share: number, y: number): number {
      const left = place(0, y, 0).x
      const unit = place(1, y, 0).x - left
      return (-40 + share * (width + 80) - left) / unit
    }

    function move(now: number, step: number) {
      step = Math.min(step, 0.03) // after a hidden tab comes back
      const { mood, wells: wanted, homes } = scene.current
      for (const well of wells) {
        const goal = wanted.find((w) => w.x === well.x && w.y === well.y)?.depth ?? 0
        well.depth += (goal - well.depth) * Math.min(1, step * 3.2)
      }
      rough += ((mood === 'ask' ? 1 : 0.5) - rough) * Math.min(1, step * 2)
      marbles.forEach((m, i) => {
        // They bump into each other, so ten in one hollow still look like ten.
        for (const other of marbles) {
          const dx = m.x - other.x
          const dy = (m.y - other.y) * 1.3
          const away = Math.hypot(dx, dy)
          if (away === 0 || away > BUMP) continue
          m.vx += ((dx / away) * (BUMP - away) * step * 90) / BUMP / 2
          m.vy += ((dy / away) * (BUMP - away) * step * 90) / BUMP / 2
        }
        // Downhill, like a real marble. That's all "gradient" means.
        const e = 0.02
        m.vx -= ((ground(m.x + e, m.y, now) - ground(m.x - e, m.y, now)) / (2 * e)) * step * 1.4
        m.vy -= ((ground(m.x, m.y + e, now) - ground(m.x, m.y - e, now)) / (2 * e)) * step * 1.4
        const home =
          mood === 'thanks' ? SMILE[i] : mood === 'rest' ? wells.at(-1) : wanted[homes[i] ?? -1]
        if (home) {
          const pull = mood === 'thanks' ? 30 : 13
          m.vx += (home.x - m.x) * step * pull
          m.vy += (home.y - m.y) * step * pull
        }
        // Walls you can't see, so none of them roll away.
        m.vx -= Math.sign(m.x) * Math.max(0, Math.abs(m.x) - 0.85) * step * 20
        m.vy += (Math.max(0, 0.08 - m.y) - Math.max(0, m.y - 0.9)) * step * 20
        const drag = Math.exp(-step * (home ? 4.5 : 0.9))
        m.vx *= drag
        m.vy *= drag
        m.x += m.vx * step
        m.y += m.vy * step
      })
      waves.current = waves.current.filter((start) => now - start < 2200)
    }

    function paint(now: number) {
      draw.clearRect(0, 0, width, height)
      const rows = width < 600 ? 30 : 42
      const columns = width < 600 ? 84 : 130
      const human = wells[WELLS.length]!
      const behind = [...marbles].sort((a, b) => b.y - a.y)

      for (let row = 0; row <= rows; row++) {
        const y = 1.25 - (1.4 * row) / rows
        const near = Math.max(0, Math.min(1, 1.15 - y))
        const light = draw.createLinearGradient(0, 0, width, 0)
        const line = new Path2D()
        const cover = new Path2D()
        for (let column = 0; column <= columns; column++) {
          const x = across(column / columns, y)
          const h = ground(x, y, now)
          const spot = place(x, y, h)
          line.lineTo(spot.x, spot.y)
          cover.lineTo(spot.x, spot.y)
          if (column % 6 === 0) {
            const away = (x - human.x) ** 2 + ((y - human.y) * 1.4) ** 2
            const warm = Math.min(1, (human.depth / 0.3) * Math.exp(-away / 0.03))
            light.addColorStop(Math.max(0, Math.min(1, spot.x / width)), tint(h, near, warm))
          }
        }
        // Painting the ground under each line hides what's behind it. A strip is
        // enough, since the next lines cover the rest.
        const strip = height * 0.3
        cover.lineTo(width * 1.5, place(0, y, 0).y + strip)
        cover.lineTo(-width * 0.5, place(0, y, 0).y + strip)
        draw.fillStyle = INK
        draw.fill(cover)
        draw.strokeStyle = light
        draw.lineWidth = 0.7 + 0.9 * (row / rows)
        draw.stroke(line)
      }
      for (const m of behind) {
        const spot = place(m.x, m.y, ground(m.x, m.y, now))
        const size = Math.max(9, Math.min(width, 1300) * 0.0125) * spot.size * 8
        draw.drawImage(MARBLE, spot.x - size / 2, spot.y - size * 0.63, size, size)
      }
    }

    /** Labels sit above their spot, inside the screen, and off each other. */
    function follow(now: number) {
      const taken: { left: number; right: number; top: number }[] = []
      // Yours gets its place first. It's the last one in the list.
      for (let i = scene.current.wells.length - 1; i >= 0; i--) {
        const well = scene.current.wells[i]!
        const label = labels.current[i]
        const name = label?.firstElementChild as HTMLElement | null
        if (!label || !name) continue
        const spot = place(well.x, well.y, ground(well.x, well.y, now))
        const half = name.offsetWidth / 2
        const shift = Math.max(half + 8 - spot.x, Math.min(0, width - 8 - half - spot.x))
        const left = spot.x + shift - half
        const right = left + half * 2
        let stem = well.mine ? 78 : 42 + 4 * (well.times ?? 0)
        // Higher and higher until nothing is in the way.
        while (
          taken.some(
            (other) =>
              left < other.right + 6 &&
              right > other.left - 6 &&
              Math.abs(spot.y - stem - other.top) < 44,
          )
        )
          stem += 8
        // On a small screen they may not all fit below the words. Screen readers
        // still get every one.
        const fits = spot.y - stem > (width < 600 ? 100 : 0)
        label.style.visibility = fits ? 'visible' : 'hidden'
        if (fits) taken.push({ left, right, top: spot.y - stem })
        label.style.transform = `translate(${spot.x}px, ${spot.y}px)`
        label.style.setProperty('--stem', `${stem}px`)
        label.style.setProperty('--shift', `${shift}px`)
      }
    }

    function settle() {
      for (let i = 0; i < 400; i++) move(0, 0.03)
      paint(0)
      follow(0)
    }

    let last = performance.now()
    function loop(now: number) {
      // Small steps, so a slow phone gets fewer frames and not wilder marbles.
      const steps = Math.min(8, Math.ceil((now - last) / 20))
      for (let i = 0; i < steps; i++) move(now, (now - last) / 1000 / steps)
      last = now
      paint(now)
      follow(now)
      frame = requestAnimationFrame(loop)
    }

    settled.current = settle
    const watch = new ResizeObserver(resize)
    watch.observe(board)
    resize()
    if (!calm) frame = requestAnimationFrame(loop)
    return () => {
      watch.disconnect()
      cancelAnimationFrame(frame)
    }
  }, [])

  return (
    <div className="landscape" aria-hidden="true">
      <canvas ref={canvas} />
      {mood === 'reveal' && (
        <>
          {shown.map((guess, i) => (
            <span key={guess.text} ref={(el) => void (labels.current[i] = el)}>
              <b>
                {guess.text} <i>{guess.times}×</i>
              </b>
            </span>
          ))}
          {mine && (
            <span className="mine" ref={(el) => void (labels.current[shown.length] = el)}>
              <b>{mine}</b>
            </span>
          )}
        </>
      )}
    </div>
  )
}

/** Violet that gets lighter with height and closeness, and coral where people are. */
function tint(h: number, near: number, warm: number): string {
  const lift = Math.max(0, Math.min(1, 0.42 + h * 2.6))
  const mix = (cold: number, hot: number) => Math.round(cold + (hot - cold) * warm)
  const r = mix(98 + 130 * lift ** 2, 255)
  const g = mix(58 + 150 * lift ** 2, 118)
  const b = mix(225 + 30 * lift, 82)
  const strength = (0.2 + 0.8 * near) * (0.4 + 0.6 * Math.max(lift, warm))
  return `rgba(${r}, ${g}, ${b}, ${strength})`
}

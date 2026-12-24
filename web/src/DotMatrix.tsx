import { useEffect, useRef } from 'react'

export type Mood = 'ask' | 'thanks' | 'rest'

// Drawn like an old departure board. "o" is the eye, the one dot that isn't white.
const GLYPHS: Record<Mood, string[]> = {
  ask: [
    '..#######..',
    '.#########.',
    '###.....###',
    '##.......##',
    '.........##',
    '........###',
    '.......###.',
    '......###..',
    '.....###...',
    '.....##....',
    '.....##....',
    '...........',
    '.....oo....',
    '.....oo....',
  ],
  thanks: [
    '...........',
    '..##...##..',
    '..##...##..',
    '..##...##..',
    '...........',
    '.....oo....',
    '.....oo....',
    '##.......##',
    '##.......##',
    '###.....###',
    '.###...###.',
    '..#######..',
    '...#####...',
    '...........',
  ],
  rest: [
    '...........',
    '...........',
    '...........',
    '...........',
    '####...####',
    '####...####',
    '...........',
    '...........',
    '...........',
    '..#######..',
    '..#######..',
    '...........',
    '...........',
    '.....oo....',
  ],
}
const GLYPH_WIDTH = 11
const GLYPH_HEIGHT = 14
const SPEED = 0.55 // how far a ripple travels, in pixels per millisecond
const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches

interface Props {
  mood: Mood
  /** Goes up by one for every keystroke. Each change sends a ripple out from the eye. */
  pulse: number
}

export default function DotMatrix({ mood, pulse }: Props) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const glyph = useRef(GLYPHS[mood])
  const ripples = useRef<number[]>([])

  useEffect(() => {
    glyph.current = GLYPHS[mood]
    ripples.current.push(performance.now())
  }, [mood])

  useEffect(() => {
    if (pulse) ripples.current.push(performance.now())
  }, [pulse])

  useEffect(() => {
    const board = canvas.current!
    const draw = board.getContext('2d')!
    let frame = 0
    let width = 0
    let height = 0
    let gap = 20
    let sizes = new Float32Array(0)
    let pointer = { x: -999, y: -999 }

    function resize() {
      const ratio = Math.min(devicePixelRatio, 2)
      width = board.clientWidth
      height = board.clientHeight
      board.width = width * ratio
      board.height = height * ratio
      draw.setTransform(ratio, 0, 0, ratio, 0, 0)
      gap = Math.min(width / (GLYPH_WIDTH + 5), height / (GLYPH_HEIGHT + 4))
      sizes = new Float32Array((Math.ceil(width / gap) + 1) * (Math.ceil(height / gap) + 1))
      if (calm) paint(performance.now())
    }

    function paint(now: number) {
      draw.clearRect(0, 0, width, height)
      ripples.current = ripples.current.filter((start) => now - start < 1600)
      const columns = Math.ceil(width / gap) + 1
      const rows = Math.ceil(height / gap) + 1
      const left = Math.round((columns - 1 - GLYPH_WIDTH) / 2)
      const top = Math.round((rows - 1 - GLYPH_HEIGHT) / 2)
      const eyeX = (left + 6) * gap
      const eyeY = (top + 13) * gap
      const blinking = !calm && now % 4200 < 140

      for (let row = 0; row < rows; row++) {
        for (let column = 0; column < columns; column++) {
          const x = (column + 0.5) * gap
          const y = (row + 0.5) * gap
          const mark = glyph.current[row - top]?.[column - left] ?? '.'
          const isEye = mark === 'o'

          // The background dots grow from one corner to the other: a gradient made of dots.
          const slope = (column / columns + row / rows) / 2
          let target =
            mark === '#' ? 0.4 : isEye ? (blinking ? 0.08 : 0.42) : 0.03 + 0.15 * slope ** 2
          const near = Math.hypot(x - pointer.x, y - pointer.y) / gap
          if (near < 3.5) target += 0.14 * (1 - near / 3.5)
          for (const start of ripples.current) {
            const away = Math.hypot(x - eyeX, y - eyeY) - (now - start) * SPEED
            if (Math.abs(away) < gap * 1.6) target += mark === '.' ? 0.16 : 0.06
          }

          const i = row * columns + column
          sizes[i] = calm ? target : sizes[i]! + (target - sizes[i]!) * 0.16
          draw.fillStyle = isEye ? '#ff6b4a' : mark === '#' ? '#ffffff' : '#a58cff'
          draw.beginPath()
          draw.arc(x, y, Math.min(sizes[i], 0.47) * gap, 0, 7)
          draw.fill()
        }
      }
    }

    function loop(now: number) {
      paint(now)
      frame = requestAnimationFrame(loop)
    }

    function follow(event: PointerEvent) {
      const box = board.getBoundingClientRect()
      pointer = { x: event.clientX - box.left, y: event.clientY - box.top }
    }

    const watch = new ResizeObserver(resize)
    watch.observe(board)
    resize()
    if (!calm) {
      window.addEventListener('pointermove', follow)
      frame = requestAnimationFrame(loop)
    }
    return () => {
      watch.disconnect()
      window.removeEventListener('pointermove', follow)
      cancelAnimationFrame(frame)
    }
  }, [])

  return <canvas className="matrix" ref={canvas} aria-hidden="true" />
}

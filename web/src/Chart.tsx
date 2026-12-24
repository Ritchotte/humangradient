import { type PointerEvent, useEffect, useRef, useState } from 'react'
import type { Arm, Progress } from './types.ts'

const SIDES: Record<Arm, string> = { own: 'Its own picks', random: 'Random picks' }
const ARMS: Arm[] = ['own', 'random']
const HEIGHT = 380
const EDGE = { top: 20, right: 132, bottom: 44, left: 44 }

function niceStep(range: number): number {
  return [1, 2, 5, 10, 20, 50, 100].find((step) => range / step <= 5) ?? 200
}

export default function Chart({ progress, most }: { progress: Progress[]; most: number }) {
  const frame = useRef<HTMLElement>(null)
  const [width, setWidth] = useState(640)
  const [near, setNear] = useState<number | null>(null)

  useEffect(() => {
    const watch = new ResizeObserver(([entry]) => entry && setWidth(entry.contentRect.width))
    watch.observe(frame.current!)
    return () => watch.disconnect()
  }, [])

  const lines = ARMS.map((arm) => ({
    arm,
    points: progress.filter((p) => p.arm === arm).map((p) => ({ ...p, net: p.gained - p.lost })),
  }))
  const nets = lines.flatMap((line) => line.points.map((p) => p.net))
  const step = niceStep(Math.max(4, ...nets) - Math.min(0, ...nets))
  const high = Math.ceil(Math.max(4, ...nets) / step) * step
  const low = Math.floor(Math.min(0, ...nets) / step) * step

  const right = width < 560 ? 20 : EDGE.right
  const x = (asked: number) => EDGE.left + (asked / most) * (width - EDGE.left - right)
  const y = (net: number) =>
    EDGE.top + ((high - net) / (high - low)) * (HEIGHT - EDGE.top - EDGE.bottom)

  const marks: number[] = []
  for (let net = low; net <= high; net += step) marks.push(net)
  const asked = [...new Set(progress.map((p) => p.asked))].sort((a, b) => a - b)

  function move(event: PointerEvent<SVGSVGElement>) {
    const at = event.clientX - event.currentTarget.getBoundingClientRect().left
    setNear(asked.reduce((best, n) => (Math.abs(x(n) - at) < Math.abs(x(best) - at) ? n : best), 0))
  }

  // Keep the two names at the line ends from landing on top of each other.
  const ends = lines
    .flatMap((line) => {
      const last = line.points.at(-1)
      return last ? [{ arm: line.arm, asked: last.asked, y: y(last.net) }] : []
    })
    .sort((a, b) => a.y - b.y)
  const [upper, lower] = ends
  if (upper && lower && lower.y - upper.y < 20) {
    const middle = (upper.y + lower.y) / 2
    upper.y = middle - 10
    lower.y = middle + 10
  }

  return (
    <figure className="chart" ref={frame}>
      <svg
        width={width}
        height={HEIGHT}
        role="img"
        aria-label="Facts gained minus facts lost, against questions asked. The same numbers are in the table below."
        onPointerMove={move}
        onPointerLeave={() => setNear(null)}
      >
        {marks.map((net) => (
          <g key={net}>
            <line
              className={net === 0 ? 'zero' : 'grid'}
              x1={EDGE.left}
              x2={width - right}
              y1={y(net)}
              y2={y(net)}
            />
            <text className="mono" x={EDGE.left - 12} y={y(net) + 4} textAnchor="end">
              {net}
            </text>
          </g>
        ))}
        {asked.map((n) => (
          <text className="mono" key={n} x={x(n)} y={HEIGHT - 22} textAnchor="middle">
            {n}
          </text>
        ))}
        <text x={EDGE.left} y={HEIGHT - 2}>
          Questions asked
        </text>
        {near !== null && (
          <line className="near" x1={x(near)} x2={x(near)} y1={EDGE.top} y2={y(low)} />
        )}
        {lines.map((line) => (
          <g key={line.arm} className={`line ${line.arm}`}>
            <polyline points={line.points.map((p) => `${x(p.asked)},${y(p.net)}`).join(' ')} />
            {line.points.map((p) => (
              <circle key={p.asked} cx={x(p.asked)} cy={y(p.net)} r="5.5" />
            ))}
          </g>
        ))}
        {ends.map((end) => (
          <text key={end.arm} className="end" x={x(end.asked) + 14} y={end.y + 5}>
            {SIDES[end.arm]}
          </text>
        ))}
      </svg>
      {near !== null && (
        <div className="tip" style={{ left: Math.max(0, Math.min(x(near) + 12, width - 190)) }}>
          <strong>After {near} questions</strong>
          {lines.map((line) => {
            const point = line.points.find((p) => p.asked === near)
            return (
              point && (
                <span key={line.arm}>
                  <i className={line.arm} /> {SIDES[line.arm]}: {point.net}
                </span>
              )
            )
          })}
        </div>
      )}
      <details>
        <summary>Show the numbers</summary>
        <table>
          <thead>
            <tr>
              <th>Side</th>
              <th>Asked</th>
              <th>Gained</th>
              <th>Lost</th>
            </tr>
          </thead>
          <tbody>
            {progress.map((p) => (
              <tr key={p.arm + p.number}>
                <td>{SIDES[p.arm]}</td>
                <td>{p.asked}</td>
                <td>{p.gained}</td>
                <td>{p.lost}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  )
}

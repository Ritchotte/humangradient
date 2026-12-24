import { OrbitControls } from '@react-three/drei'
import { Canvas, useFrame } from '@react-three/fiber'
import { type RefObject, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { Color, type InstancedMesh, Object3D, Vector3 } from 'three'
import type { PageProps } from './App.tsx'
import { call } from './api.ts'
import type { BrainRound, Feature, Moved } from './types.ts'
import { usePolled } from './usePolled.ts'

const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
const QUIET = new Color('#4a3a80')
const UP = new Color('#ffffff')
const DOWN = new Color('#ff6b4a')
// Stand further back on a narrow screen, so the whole cloud fits.
const FAR = window.innerWidth < 760 ? 4.2 : 3.2

const keyOf = (feature: { layer: number; id: number }) => `${feature.layer}/${feature.id}`

export default function Brain({ snapshot }: PageProps) {
  const { data: rounds, error } = usePolled<BrainRound[]>('/brain.json')
  const [map, setMap] = useState<Feature[] | null>(null)
  const [chosen, setChosen] = useState<number | null>(null)
  const [picked, setPicked] = useState<string | null>(null)
  const tagRef = useRef<HTMLSpanElement>(null)

  useEffect(() => {
    call<Feature[]>('/brain-map.json').then(setMap, () => setMap([]))
  }, [])

  const places = useMemo(() => new Map((map ?? []).map((f) => [keyOf(f), f])), [map])
  if (!rounds || !map) return <p className="wide">{error ?? 'Loading…'}</p>

  const last = rounds.length - 1
  const index = Math.min(chosen ?? last, last)
  const round = rounds[index]
  const moved = round?.moved ?? []
  const selected = moved.find((m) => keyOf(m) === picked)
  const place = selected && places.get(keyOf(selected))
  const nameOf = (m: Moved) => places.get(keyOf(m))?.label ?? `Feature ${m.id}`

  return (
    <>
      <section className="brain">
        <div className="scene">
          <Canvas flat camera={{ position: [0, 0.3, FAR], fov: 45 }} dpr={[1, 2]}>
            <Dots map={map} moved={moved} picked={picked} onPick={setPicked} />
            {place && <Follow feature={place} tagRef={tagRef} />}
            <OrbitControls
              enablePan={false}
              enableZoom={false}
              autoRotate={!calm && !picked}
              autoRotateSpeed={0.6}
            />
          </Canvas>
          {place && (
            <span className="tag" ref={tagRef}>
              {place.label}
            </span>
          )}
        </div>

        <div className="panel">
          <h1>What moved inside it</h1>
          <p>
            Each dot is a feature, a pattern the model reacts to. After a lesson, white ones got
            more active and orange ones less. They only light up if they moved more than they did
            when it was trained on scrambled answers.
          </p>
          {snapshot?.brain === 'fake' && (
            <p className="pretend">
              These features are made up, so this only shows how the page works.
            </p>
          )}
          {round ? (
            <>
              <label htmlFor="round">
                Round {round.number}, {round.arm === 'own' ? 'its own picks' : 'random picks'}
              </label>
              <input
                id="round"
                type="range"
                min="0"
                max={last}
                value={index}
                onChange={(event) => {
                  setChosen(Number(event.target.value))
                  setPicked(null)
                }}
              />
              {moved.length ? (
                <ol className="moved">
                  {moved.slice(0, 8).map((m) => (
                    <li key={keyOf(m)}>
                      <button
                        aria-pressed={picked === keyOf(m)}
                        onClick={() => setPicked(picked === keyOf(m) ? null : keyOf(m))}
                      >
                        <i className={m.change > 0 ? 'up' : 'down'} />
                        <span>{nameOf(m)}</span>
                        <small>
                          {m.change > 0 ? '+' : ''}
                          {m.change.toFixed(2)}
                        </small>
                      </button>
                    </li>
                  ))}
                </ol>
              ) : (
                <p>Nothing moved more than it did for scrambled answers.</p>
              )}
              {selected && (
                <p role="status">
                  Training on scrambled answers only changed this one by {selected.control}. It's in
                  layer {selected.layer}.
                </p>
              )}
            </>
          ) : (
            <p>Nothing has been trained yet. The first dots light up after the first round.</p>
          )}
        </div>
      </section>

      <div className="wide columns">
        {round && (
          <section>
            <h2>What people taught it</h2>
            {round.lessons.length ? (
              <ul className="taught">
                {round.lessons.map((lesson) => (
                  <li key={lesson.text}>
                    {lesson.text} <strong>{lesson.answer}</strong>
                  </li>
                ))}
              </ul>
            ) : (
              <p>Nothing. No answers made it through this round.</p>
            )}
          </section>
        )}
        <section>
          <h2>What this can and can't tell you</h2>
          <p>
            It can say that these features responded differently after a lesson, and that they moved
            more than nonsense moved them. It can't show where an answer is stored.
          </p>
          <p>
            The labels are written by another AI and can be wrong. Dots that are close together are
            similar features, but this isn't what a brain looks like.
          </p>
        </section>
      </div>
    </>
  )
}

/** Keeps the label beside its dot while the cloud turns. */
function Follow({
  feature,
  tagRef,
}: {
  feature: Feature
  tagRef: RefObject<HTMLSpanElement | null>
}) {
  const spot = useRef(new Vector3())
  useFrame(({ camera, size }) => {
    if (!tagRef.current) return
    const { x, y } = spot.current.set(feature.x, feature.y, feature.z).project(camera)
    tagRef.current.style.left = `${((x + 1) / 2) * size.width}px`
    tagRef.current.style.top = `${((1 - y) / 2) * size.height}px`
  })
  return null
}

interface DotsProps {
  map: Feature[]
  moved: Moved[]
  picked: string | null
  onPick: (key: string) => void
}

function Dots({ map, moved, picked, onPick }: DotsProps) {
  const mesh = useRef<InstancedMesh>(null)
  const strengths = useMemo(() => {
    const most = Math.max(...moved.map((m) => Math.abs(m.change)), 0.001)
    return new Map(moved.map((m) => [keyOf(m), m.change / most]))
  }, [moved])

  useLayoutEffect(() => {
    const dots = mesh.current!
    const spot = new Object3D()
    const color = new Color()
    map.forEach((feature, i) => {
      const strength = strengths.get(keyOf(feature)) ?? 0
      const isPicked = picked === keyOf(feature)
      spot.position.set(feature.x, feature.y, feature.z)
      spot.scale.setScalar(isPicked ? 4 : 1 + 2.2 * Math.abs(strength))
      spot.updateMatrix()
      dots.setMatrixAt(i, spot.matrix)
      color.copy(QUIET)
      if (strength) color.lerp(strength > 0 ? UP : DOWN, 0.65 + 0.35 * Math.abs(strength))
      dots.setColorAt(i, color)
    })
    dots.instanceMatrix.needsUpdate = true
    if (dots.instanceColor) dots.instanceColor.needsUpdate = true
    dots.computeBoundingSphere()
  }, [map, strengths, picked])

  return (
    <instancedMesh
      ref={mesh}
      args={[undefined, undefined, map.length]}
      onClick={(event) => {
        event.stopPropagation()
        const feature = map[event.instanceId ?? -1]
        if (feature && strengths.has(keyOf(feature))) onPick(keyOf(feature))
      }}
    >
      <sphereGeometry args={[0.011, 14, 10]} />
      <meshBasicMaterial />
    </instancedMesh>
  )
}

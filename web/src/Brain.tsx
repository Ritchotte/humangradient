import { OrbitControls } from '@react-three/drei'
import { Canvas, useFrame } from '@react-three/fiber'
import { type RefObject, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  AdditiveBlending,
  CanvasTexture,
  Color,
  type Group,
  type InstancedMesh,
  Object3D,
  Vector3,
} from 'three'
import type { PageProps } from './App.tsx'
import { call } from './api.ts'
import type { BrainRound, Feature, Moved } from './types.ts'
import { usePolled } from './usePolled.ts'

const calm = window.matchMedia('(prefers-reduced-motion: reduce)').matches
const QUIET = new Color('#7a5cf0')
const MOVED = new Color('#ff6b4a') // coral means people did it, here and everywhere else
const PICKED = new Color('#ffffff')
// Stand further back on a narrow screen, so the whole cloud fits.
const FAR = window.innerWidth < 760 ? 4.4 : 3.8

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
            {/* Dots further away sink into the dark, which is what makes it look deep. */}
            <fog attach="fog" args={['#07040f', FAR - 0.7, FAR + 1.5]} />
            <Glow key={index} places={places} moved={moved} />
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
            Each dot is a feature, a pattern the model reacts to. The coral ones moved after people
            taught it something, and the big ones moved most. A dot only lights up if it moved more
            than it did when the model was trained on scrambled answers.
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

/** A soft round light, drawn once and used for every glow. */
const LIGHT = document.createElement('canvas')
{
  LIGHT.width = LIGHT.height = 64
  const draw = LIGHT.getContext('2d')!
  const fade = draw.createRadialGradient(32, 32, 0, 32, 32, 32)
  fade.addColorStop(0, '#fff')
  fade.addColorStop(0.3, '#ffffff70')
  fade.addColorStop(1, '#ffffff00')
  draw.fillStyle = fade
  draw.fillRect(0, 0, 64, 64)
}

/** The light around features that moved. It swells up each time a round is shown. */
function Glow({ places, moved }: { places: Map<string, Feature>; moved: Moved[] }) {
  const group = useRef<Group>(null)
  const texture = useMemo(() => new CanvasTexture(LIGHT), [])
  const most = Math.max(...moved.map((m) => Math.abs(m.change)), 0.001)

  useFrame((_, seconds) => {
    group.current?.children.forEach((light, i) => {
      const size = 0.08 + 0.18 * Math.abs((moved[i]?.change ?? 0) / most)
      const grown = calm ? size : light.scale.x + (size - light.scale.x) * Math.min(1, seconds * 3)
      light.scale.setScalar(grown)
    })
  })

  return (
    <group ref={group}>
      {moved.map((m) => {
        const place = places.get(keyOf(m))
        return (
          <sprite key={keyOf(m)} scale={0} position={place && [place.x, place.y, place.z]}>
            <spriteMaterial
              map={texture}
              color={MOVED}
              opacity={0.8}
              blending={AdditiveBlending}
              depthWrite={false}
            />
          </sprite>
        )
      })}
    </group>
  )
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
      spot.scale.setScalar(isPicked ? 3.4 : 1 + 1.6 * Math.abs(strength))
      spot.updateMatrix()
      dots.setMatrixAt(i, spot.matrix)
      color.copy(QUIET)
      if (strength) color.lerp(MOVED, 0.7 + 0.3 * Math.abs(strength))
      if (isPicked) color.copy(PICKED)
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

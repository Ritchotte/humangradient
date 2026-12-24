import { useEffect, useState } from 'react'
import { call, messageOf } from './api.ts'

const EVERY = 10_000

export interface Polled<T> {
  data: T | null
  error: string | null
}

export function usePolled<T>(path: string): Polled<T> {
  const [state, setState] = useState<Polled<T>>({ data: null, error: null })

  useEffect(() => {
    let stopped = false
    async function load() {
      // A tab nobody is looking at doesn't need fresh numbers.
      if (document.hidden) return
      try {
        const data = await call<T>(path)
        if (!stopped) setState({ data, error: null })
      } catch (error) {
        if (!stopped) setState((old) => ({ ...old, error: messageOf(error) }))
      }
    }
    void load()
    const timer = setInterval(load, EVERY)
    document.addEventListener('visibilitychange', load)
    return () => {
      stopped = true
      clearInterval(timer)
      document.removeEventListener('visibilitychange', load)
    }
  }, [path])

  return state
}

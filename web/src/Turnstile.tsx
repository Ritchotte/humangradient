import { useEffect, useRef } from 'react'

declare global {
  interface Window {
    turnstile?: {
      render(
        element: HTMLElement,
        options: { sitekey: string; callback: (token: string) => void },
      ): string
      remove(widget: string): void
    }
  }
}

const KEY = import.meta.env.VITE_TURNSTILE_KEY
const SCRIPT = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit'

let loading: Promise<void> | undefined

function load(): Promise<void> {
  loading ??= new Promise((resolve, reject) => {
    const script = document.createElement('script')
    script.src = SCRIPT
    script.onload = () => resolve()
    script.onerror = reject
    document.head.append(script)
  })
  return loading
}

/** Cloudflare's bot check. Shows nothing unless a key is set. */
export default function Turnstile({ onToken }: { onToken: (token: string) => void }) {
  const spot = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!KEY) return
    let widget: string | undefined
    let stopped = false
    load().then(() => {
      if (stopped || !spot.current) return
      widget = window.turnstile?.render(spot.current, { sitekey: KEY, callback: onToken })
    }, console.error)
    return () => {
      stopped = true
      if (widget) window.turnstile?.remove(widget)
    }
  }, [onToken])

  return KEY ? <div ref={spot} /> : null
}

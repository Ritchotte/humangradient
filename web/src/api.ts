const BASE = import.meta.env.VITE_API_URL ?? 'http://localhost:8000'

export class ApiError extends Error {
  status: number

  constructor(message: string, status = 0) {
    super(message)
    this.status = status
  }
}

let temporaryId: string | undefined

function browserId(): string {
  try {
    let id = localStorage.getItem('browser-id')
    if (!id) {
      id = crypto.randomUUID()
      localStorage.setItem('browser-id', id)
    }
    return id
  } catch {
    // Private windows can block storage. The id then lasts until the tab closes.
    return (temporaryId ??= crypto.randomUUID())
  }
}

interface Options {
  body?: object
  token?: string
}

export async function call<T>(path: string, { body, token }: Options = {}): Promise<T> {
  const headers: Record<string, string> = { 'x-browser-id': browserId() }
  if (body) headers['content-type'] = 'application/json'
  if (token) headers.authorization = `Bearer ${token}`

  let response: Response
  try {
    response = await fetch(BASE + path, {
      method: body ? 'POST' : 'GET',
      headers,
      body: body ? JSON.stringify(body) : undefined,
    })
  } catch {
    throw new ApiError("I can't reach the server. Check your connection and try again.")
  }

  const data = (await response.json().catch(() => ({}))) as T & { detail?: unknown }
  if (!response.ok) {
    const message =
      typeof data.detail === 'string' ? data.detail : 'Something went wrong. Try again.'
    throw new ApiError(message, response.status)
  }
  return data
}

export function messageOf(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}

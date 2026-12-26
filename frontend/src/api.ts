const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL?.replace(/\/+$/, '')
  || (import.meta.env.DEV ? '' : 'https://ironpulse-production-a506cf20.up.railway.app')
)

function apiUrl(path: string): string {
  return `${API_BASE_URL}${path.startsWith('/') ? path : `/${path}`}`
}

export function apiFetch(input: string, init?: RequestInit): Promise<Response> {
  return fetch(apiUrl(input), init)
}

export async function fetchJson<T>(input: string, init?: RequestInit): Promise<T> {
  const response = await apiFetch(input, init)
  const contentType = response.headers.get('content-type') ?? ''
  const text = await response.text()
  if (!contentType.includes('application/json')) {
    throw new Error(
      response.status === 404
        ? 'API configuration is missing. Set VITE_API_BASE_URL to the deployed backend origin.'
        : `API returned ${response.status} ${response.statusText || ''} instead of JSON.`,
    )
  }
  let body: T & { detail?: string }
  try {
    body = JSON.parse(text) as T & { detail?: string }
  } catch {
    throw new Error(`API returned invalid JSON (HTTP ${response.status}).`)
  }
  if (!response.ok) {
    throw new Error(body.detail ?? `Request failed: ${response.status}`)
  }
  if (body.detail) {
    throw new Error(body.detail)
  }
  return body as T
}

export function newTrainingJobId(): string {
  return typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function'
    ? crypto.randomUUID()
    : `training-${Date.now()}-${Math.random().toString(16).slice(2)}`
}

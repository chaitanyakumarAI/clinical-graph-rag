// The active domain (device troubleshooting, medical, ...) and a fetch wrapper
// that tells the API which one every request is for.
//
// The backend owns all domain knowledge (domains/*.py). The UI asks
// GET /domain for the active pack's entity types, colours, shapes and example
// questions, so a new domain needs no frontend change.

import { setEntityTypes } from './entityTypes'

// Where the API is. Empty (the default) means the same site as the UI: the Vite
// proxy, nginx, or the API serving the UI itself (Dockerfile.render). Set
// VITE_API_URL at build time when the UI is hosted elsewhere (e.g. Vercel) and
// list the UI's address in the API's CORS_ORIGINS.
const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '')
export const apiUrl = (path) => (path.startsWith('/') ? API_BASE + path : path)

const STORAGE_KEY = 'domain'

const readSaved = () => {
  try { return localStorage.getItem(STORAGE_KEY) } catch { return null }
}

let current = readSaved()   // null → the server's default

export const currentDomain = () => current

// Admin token for uploads and deletes, when the server asks for one
// (ADMIN_TOKEN on the backend). Kept on this device until "Lock" is pressed.
const TOKEN_KEY = 'adminToken'
let adminToken = (() => { try { return localStorage.getItem(TOKEN_KEY) } catch { return null } })()

export const getAdminToken = () => adminToken

export function setAdminToken(token) {
  adminToken = token || null
  try {
    if (adminToken) localStorage.setItem(TOKEN_KEY, adminToken)
    else localStorage.removeItem(TOKEN_KEY)
  } catch { /* private mode: kept for this page only */ }
}

// fetch() with the X-Domain header (and the admin token on requests that
// change something); use for every API call
export function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {})
  if (current) headers.set('X-Domain', current)
  const method = (options.method || 'GET').toUpperCase()
  if (adminToken && method !== 'GET') headers.set('X-Admin-Token', adminToken)
  return fetch(apiUrl(url), { ...options, headers })
}

// POST /admin/check with `token`: true if the server accepts it
export async function checkAdminToken(token) {
  const res = await fetch(apiUrl('/admin/check'), { method: 'POST', headers: { 'X-Admin-Token': token } })
  if (res.status === 401) return false
  if (!res.ok) throw new Error(`/admin/check returned HTTP ${res.status}`)
  return true
}

// GET /domains → { default, domains: [{name, title, subject}] }
export async function loadDomainList() {
  const res = await fetch(apiUrl('/domains'))
  if (!res.ok) throw new Error(`/domains returned HTTP ${res.status}`)
  return res.json()
}

// Make `name` active, load its UI config and apply its entity types.
// An unknown saved name (a domain that was removed) falls back to the default.
export async function activateDomain(name) {
  current = name || null
  let res = await apiFetch('/domain')
  if (res.status === 400 && current) {
    current = null
    res = await apiFetch('/domain')
  }
  if (!res.ok) throw new Error(`/domain returned HTTP ${res.status}`)
  const config = await res.json()
  current = config.name
  try { localStorage.setItem(STORAGE_KEY, current) } catch { /* private mode */ }
  setEntityTypes(config.entity_types)
  document.title = config.title
  return config
}

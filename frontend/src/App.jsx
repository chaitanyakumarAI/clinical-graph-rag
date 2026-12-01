import { useState, useCallback, useEffect } from 'react'
import './index.css'
import { UploadPanel }    from './UploadPanel'
import { QueryPanel }     from './QueryPanel'
import { GraphExplorer }  from './GraphExplorer'
import { StatsDashboard } from './StatsDashboard'
import { Icon, Logo }     from './Icon'
import { activateDomain, apiUrl, currentDomain, loadDomainList } from './domain'

const PAGES = [
  { id: 'query',  label: 'Ask',       icon: 'ask'    },
  { id: 'graph',  label: 'Graph',     icon: 'graph'  },
  { id: 'upload', label: 'Documents', icon: 'file'   },
  { id: 'stats',  label: 'Overview',  icon: 'chart'  },
]

const HEALTH_POLL_MS = 30000

const pageFromHash = () => {
  const id = window.location.hash.slice(1)
  return PAGES.some(p => p.id === id) ? id : 'query'
}

// Polls /health so a stopped backend or database shows in the sidebar
// instead of as a confusing error after the next click.
function useBackendStatus() {
  const [status, setStatus] = useState({ state: 'checking' })
  useEffect(() => {
    let alive = true
    const check = async () => {
      try {
        const res  = await fetch(apiUrl('/health'))
        const data = await res.json()
        if (alive) setStatus(data.status === 'ok'
          ? { state: 'ok', version: data.version }
          : { state: 'degraded', detail: data.error })
      } catch {
        if (alive) setStatus({ state: 'offline' })
      }
    }
    check()
    const timer = setInterval(check, HEALTH_POLL_MS)
    return () => { alive = false; clearInterval(timer) }
  }, [])
  return status
}

const STATUS_TEXT = {
  checking: 'Checking connection…',
  ok:       'All systems connected',
  degraded: 'Neo4j unreachable',
  offline:  'Backend offline',
}

// The active domain: its UI config comes from GET /domain (domain.js).
// Until the backend answers, config is null and pages show their own errors.
function useDomain(backendUp) {
  const [list, setList]     = useState([])
  const [adminRequired, setAdminRequired] = useState(false)
  const [config, setConfig] = useState(null)
  const [error, setError]   = useState(null)

  const switchTo = useCallback(async name => {
    try {
      setConfig(await activateDomain(name))
      setError(null)
    } catch (e) {
      setError(e.message)
    }
  }, [])

  // (Re)load when the backend comes up, e.g. after it was offline at page load
  useEffect(() => {
    if (!backendUp || config) return
    loadDomainList().then(d => {
      setList(d.domains)
      setAdminRequired(!!d.admin_token_required)
    }).catch(() => {})
    switchTo(currentDomain())
  }, [backendUp, config, switchTo])

  return { list, config, error, switchTo, adminRequired }
}

const DOMAIN_ICON = { devices: 'wrench', medical: 'heart' }

function DomainSwitch({ list, active, onChange }) {
  if (list.length < 2) return null
  return (
    <div className="domain-switch" role="radiogroup" aria-label="Domain">
      {list.map(d => (
        <button key={d.name} type="button" role="radio" aria-checked={active === d.name}
          className={active === d.name ? 'active' : ''}
          onClick={() => active !== d.name && onChange(d.name)}>
          <Icon name={DOMAIN_ICON[d.name] || 'layers'} size={16} />
          <span className="domain-text">
            <span className="domain-title">{d.title}</span>
            <span className="domain-subject">{d.subject}</span>
          </span>
        </button>
      ))}
    </div>
  )
}

const readPref = () => {
  try { return localStorage.getItem('theme') } catch { return null }
}

// Light/dark: follows the OS until the user picks one with the toggle
const DARK_MQ = window.matchMedia('(prefers-color-scheme: dark)')

function useTheme() {
  const [pref, setPref]     = useState(readPref)
  const [osDark, setOsDark] = useState(DARK_MQ.matches)

  useEffect(() => {
    const onChange = e => setOsDark(e.matches)
    DARK_MQ.addEventListener('change', onChange)
    return () => DARK_MQ.removeEventListener('change', onChange)
  }, [])

  const theme = pref === 'light' || pref === 'dark' ? pref : (osDark ? 'dark' : 'light')

  useEffect(() => {
    if (pref) document.documentElement.dataset.theme = pref
    else delete document.documentElement.dataset.theme
  }, [pref])

  const toggle = useCallback(() => {
    const next = theme === 'dark' ? 'light' : 'dark'
    setPref(next)
    try { localStorage.setItem('theme', next) } catch { /* private mode */ }
  }, [theme])

  return [theme, toggle]
}

export default function App() {
  const [page, setPageState]              = useState(pageFromHash)
  const [highlightEntities, setHighlight] = useState([])
  // Shared document list: fetched in UploadPanel, used by the graph filter
  const [documents, setDocuments]         = useState([])
  const status = useBackendStatus()
  const [theme, toggleTheme] = useTheme()
  const domain = useDomain(status.state === 'ok' || status.state === 'degraded')
  const domainName = domain.config?.name
  const { switchTo } = domain

  // A new domain is a different graph and document set: start every page fresh
  const switchDomain = useCallback(name => {
    setHighlight([])
    setDocuments([])
    switchTo(name)
  }, [switchTo])

  const setPage = useCallback(id => {
    setPageState(id)
    window.scrollTo(0, 0)
    if (window.location.hash !== `#${id}`) window.history.pushState(null, '', `#${id}`)
  }, [])

  // Back / forward buttons move between pages
  useEffect(() => {
    const onPop = () => setPageState(pageFromHash())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const handleQueryResult = useCallback(result => {
    setHighlight([...new Set(result.linked_entities || [])])
  }, [])

  const handleDocumentsChange = useCallback(docs => setDocuments(docs), [])

  const statusMeta = status.state === 'ok'
    ? `Neo4j · Qdrant · v${status.version}`
    : status.state === 'offline' ? 'Start the API on port 8000'
    : status.detail || 'Neo4j · Qdrant'

  const themeLabel = theme === 'dark' ? 'Light theme' : 'Dark theme'

  return (
    <div className="app">
      {/* Sidebar (wide screens) */}
      <aside className="sidebar">
        <div className="brand">
          <Logo size={32} />
          <div>
            <div className="brand-name">{domain.config?.title || 'Graph RAG'}</div>
            <div className="brand-sub">Graph + vector answers</div>
          </div>
        </div>

        <DomainSwitch list={domain.list} active={domainName} onChange={switchDomain} />

        <nav className="nav" aria-label="Pages">
          {PAGES.map(p => (
            <button key={p.id} type="button"
              className={`nav-item ${page === p.id ? 'active' : ''}`}
              aria-current={page === p.id ? 'page' : undefined}
              onClick={() => setPage(p.id)}>
              <Icon name={p.icon} />
              {p.label}
              {p.id === 'upload' && documents.length > 0 && (
                <span className="nav-count" aria-label={`${documents.length} documents`}>{documents.length}</span>
              )}
            </button>
          ))}
        </nav>

        <div className="sidebar-foot">
          <div className="status-card" role="status" title={status.detail || ''}>
            <div className="status-line">
              <span className={`status-dot ${status.state}`} aria-hidden="true" />
              {STATUS_TEXT[status.state]}
            </div>
            <div className="status-meta">{statusMeta}</div>
          </div>
          <button type="button" className="theme-toggle" onClick={toggleTheme}>
            <Icon name={theme === 'dark' ? 'sun' : 'moon'} size={17} />
            {themeLabel}
          </button>
        </div>
      </aside>

      {/* Top bar + bottom tabs (narrow screens) */}
      <header className="topbar">
        <Logo size={28} />
        <span className="brand-name">{domain.config?.title || 'Graph RAG'}</span>
        <div className="topbar-right">
          {domain.list.length > 1 && (
            <select className="select select-sm domain-select" aria-label="Domain"
              value={domainName || ''} onChange={e => switchDomain(e.target.value)}>
              {domain.list.map(d => <option key={d.name} value={d.name}>{d.name}</option>)}
            </select>
          )}
          <span className={`status-dot ${status.state}`} role="status"
            aria-label={STATUS_TEXT[status.state]} title={STATUS_TEXT[status.state]} />
          <button type="button" className="btn btn-ghost btn-icon" onClick={toggleTheme}
            aria-label={themeLabel}>
            <Icon name={theme === 'dark' ? 'sun' : 'moon'} />
          </button>
        </div>
      </header>
      <nav className="tabbar" aria-label="Pages">
        {PAGES.map(p => (
          <button key={p.id} type="button"
            className={`tab-btn ${page === p.id ? 'active' : ''}`}
            aria-current={page === p.id ? 'page' : undefined}
            onClick={() => setPage(p.id)}>
            <Icon name={p.icon} size={20} />
            {p.label}
          </button>
        ))}
      </nav>

      {/* Ask and Documents stay mounted so an answer, or an upload in
          progress, survives switching pages. */}
      <main className="main" key={domainName || 'loading'}>
        {domain.error && (
          <div className="alert error" role="alert" style={{ marginBottom: 20 }}>
            <Icon name="alert" size={16} />
            <div className="alert-body">Could not load the domain settings: {domain.error}</div>
          </div>
        )}
        <div hidden={page !== 'query'}>
          <QueryPanel
            domain={domain.config}
            onQueryResult={handleQueryResult}
            onShowInGraph={() => setPage('graph')}
            backendDown={status.state === 'offline'}
          />
        </div>
        <div hidden={page !== 'upload'}>
          <UploadPanel
            domain={domain.config}
            adminRequired={domain.adminRequired}
            onSuccess={() => {}}
            onDocumentsChange={handleDocumentsChange}
          />
        </div>
        {page === 'graph' && (
          <GraphExplorer
            highlightEntities={highlightEntities}
            documents={documents}
            onClearHighlight={() => setHighlight([])}
            theme={theme}
          />
        )}
        {page === 'stats' && <StatsDashboard />}
      </main>
    </div>
  )
}

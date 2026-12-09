import { useCallback, useEffect, useRef, useState } from 'react'
import Header from './components/Header'
import KpiCards from './components/KpiCards'
import LogTable from './components/LogTable'
import QualityRatio from './components/QualityRatio'
import ResetDialog from './components/ResetDialog'
import TrendChart from './components/TrendChart'
import {
  API_BASE_URL,
  REFRESH_MS,
  STREAM_URL,
  buildExportUrl,
  fetchSummary,
  resetLogs,
} from './lib/api'
import { formatNumber } from './lib/format'

const LOG_LIMIT = 200

export default function App() {
  const [summary, setSummary] = useState(null)
  const [device, setDevice] = useState('auto')
  const [minutes, setMinutes] = useState(30)
  const [error, setError] = useState(null)
  const [initialLoading, setInitialLoading] = useState(true)
  const [live, setLive] = useState(false)
  const [lastSync, setLastSync] = useState(null)
  const [resetOpen, setResetOpen] = useState(false)
  const [resetting, setResetting] = useState(false)
  const [toast, setToast] = useState(null)

  const requestRef = useRef(0)
  const toastTimer = useRef(null)
  const sseRefreshTimer = useRef(null)

  const showToast = useCallback((message, type = 'info') => {
    clearTimeout(toastTimer.current)
    setToast({ message, type, id: Date.now() })
    toastTimer.current = setTimeout(() => setToast(null), 4500)
  }, [])

  useEffect(() => () => clearTimeout(toastTimer.current), [])

  const load = useCallback(async () => {
    const requestId = requestRef.current + 1
    requestRef.current = requestId

    try {
      const data = await fetchSummary({ device, minutes, limit: LOG_LIMIT })
      if (requestId !== requestRef.current) return
      setSummary(data)
      setError(null)
      setLastSync(data.server_time || new Date().toISOString())
    } catch (err) {
      if (requestId !== requestRef.current) return
      if (err?.code === 'ERR_CANCELED') return
      const detail =
        err?.response?.data?.error || err?.message || 'Gagal mengambil data dari bridge API'
      setError(detail)
    } finally {
      if (requestId === requestRef.current) setInitialLoading(false)
    }
  }, [device, minutes])

  const loadRef = useRef(load)
  useEffect(() => {
    loadRef.current = load
  }, [load])

  // Muat data saat filter berubah + polling berkala sebagai fallback SSE.
  useEffect(() => {
    load()
    const timer = setInterval(() => load(), REFRESH_MS)
    return () => clearInterval(timer)
  }, [load])

  // Langganan SSE: setiap payload MQTT baru langsung memicu refresh ringkasan.
  useEffect(() => {
    if (typeof window === 'undefined' || typeof window.EventSource === 'undefined') {
      return undefined
    }

    const source = new EventSource(STREAM_URL)
    source.onopen = () => setLive(true)
    source.onerror = () => setLive(false)

    const triggerRefresh = () => {
      clearTimeout(sseRefreshTimer.current)
      sseRefreshTimer.current = setTimeout(() => loadRef.current(), 250)
    }

    source.addEventListener('update', triggerRefresh)
    source.addEventListener('reset', triggerRefresh)
    source.addEventListener('status', triggerRefresh)

    return () => {
      clearTimeout(sseRefreshTimer.current)
      source.close()
      setLive(false)
    }
  }, [])

  // Jika perangkat yang dipilih hilang (mis. setelah reset), kembali ke mode otomatis.
  useEffect(() => {
    if (!summary || device === 'auto' || device === 'all') return
    const exists = (summary.devices ?? []).some((item) => item.device_id === device)
    if (!exists) setDevice('auto')
  }, [summary, device])

  const totals = summary?.totals ?? {}
  const trend = summary?.trend ?? []
  const logs = summary?.recent_logs ?? []
  const scopeDevice = summary?.scope?.device_id ?? null
  const connection = initialLoading ? 'connecting' : error ? 'offline' : live ? 'live' : 'polling'
  const resetScopeLabel = device === 'auto' || device === 'all' ? 'semua perangkat' : device

  const handleExport = useCallback(() => {
    const exportDevice = device === 'auto' ? scopeDevice || 'auto' : device
    const url = buildExportUrl({ device: exportDevice })
    const link = document.createElement('a')
    link.href = url
    link.rel = 'noopener'
    link.setAttribute('download', '')
    document.body.appendChild(link)
    link.click()
    link.remove()
    showToast('Export CSV dimulai — file akan diunduh oleh browser.', 'info')
  }, [device, scopeDevice, showToast])

  const handleReset = useCallback(async () => {
    setResetting(true)
    try {
      const result = await resetLogs({ device })
      setResetOpen(false)
      showToast(
        `Reset berhasil — ${formatNumber(result?.cleared ?? 0)} entri dihapus.`,
        'success',
      )
      await load()
    } catch (err) {
      const detail =
        err?.response?.data?.error || err?.message || 'Gagal mereset data pada bridge API.'
      showToast(detail, 'error')
    } finally {
      setResetting(false)
    }
  }, [device, load, showToast])

  const handleRetry = useCallback(() => {
    setInitialLoading(true)
    load()
  }, [load])

  return (
    <div className="app-shell">
      <Header
        summary={summary}
        connection={connection}
        lastSync={lastSync}
        device={device}
        onDeviceChange={setDevice}
        minutes={minutes}
        onMinutesChange={setMinutes}
        onExport={handleExport}
        onReset={() => setResetOpen(true)}
      />

      <div className="app">
        {error && (
          <div className="banner error" role="alert">
            <div className="banner-text">
              <strong>Koneksi ke bridge API terputus.</strong>
              <span>
                {error} — pastikan <code>node bridge.js</code> berjalan di{' '}
                <code>{API_BASE_URL}</code>.
              </span>
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={handleRetry}>
              Coba lagi
            </button>
          </div>
        )}

        <main className="app-main" aria-busy={initialLoading}>
          <KpiCards totals={totals} />

          <div className="charts-grid">
            <TrendChart trend={trend} minutes={minutes} />
            <QualityRatio totals={totals} />
          </div>

          <LogTable logs={logs} scopeKey={`${device}:${scopeDevice ?? ''}`} limit={LOG_LIMIT} />
        </main>

        <footer className="app-footer">
          <span className="footer-item">
            Bridge API <code>{API_BASE_URL}</code>
          </span>
          <span className="footer-item">
            {summary?.mqtt ? (
              <>
                MQTT <code>{summary.mqtt.topic}</code> ·{' '}
                {summary.mqtt.connected ? 'connected' : 'disconnected'}
              </>
            ) : (
              'Menunggu status MQTT…'
            )}
          </span>
          <span className="footer-item">
            Storage {summary?.storage?.mode === 'database' ? 'PostgreSQL' : 'JSON'} ·{' '}
            {formatNumber(summary?.storage?.entries ?? 0)} entri · refresh {REFRESH_MS / 1000} dtk
            {live ? ' · SSE active' : ''}
          </span>
        </footer>
      </div>

      <ResetDialog
        open={resetOpen}
        scopeLabel={resetScopeLabel}
        onCancel={() => setResetOpen(false)}
        onConfirm={handleReset}
        loading={resetting}
      />

      {toast && (
        <div className={`toast ${toast.type}`} role="status">
          <span className="toast-dot" />
          <span className="toast-message">{toast.message}</span>
          <button
            type="button"
            className="toast-close"
            onClick={() => setToast(null)}
            aria-label="Tutup notifikasi"
          >
            ×
          </button>
        </div>
      )}
    </div>
  )
}

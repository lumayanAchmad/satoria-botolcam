import { useEffect, useMemo, useState } from 'react'
import axios from 'axios'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

const API_URL = 'http://localhost:3001/api/logs'
const REFRESH_MS = 5000

const cardStyle = {
  padding: '20px',
  background: '#fff',
  borderRadius: '10px',
  boxShadow: '0 2px 6px rgba(0,0,0,0.08)',
  flex: 1,
  minWidth: '180px',
}

function formatTime(iso) {
  if (!iso) return '-'
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return iso
  return d.toLocaleTimeString('id-ID', { hour12: false })
}

function App() {
  const [logs, setLogs] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)
  const [lastSync, setLastSync] = useState(null)

  const fetchLogs = async () => {
    try {
      const res = await axios.get(API_URL, { timeout: 5000 })
      setLogs(Array.isArray(res.data) ? res.data : [])
      setError(null)
    } catch (err) {
      setError(err.message || 'Gagal mengambil data dari bridge API')
    } finally {
      setLoading(false)
      setLastSync(new Date())
    }
  }

  useEffect(() => {
    fetchLogs()
    const timer = setInterval(fetchLogs, REFRESH_MS)
    return () => clearInterval(timer)
  }, [])

  const totalCount = logs.length ? logs[logs.length - 1].total_count : 0
  const deviceId = logs.length ? logs[logs.length - 1].device_id : '-'

  // Laju produksi: jumlah entri baru dalam 60 detik terakhir.
  const ratePerMinute = useMemo(() => {
    if (!logs.length) return 0
    const now = new Date(logs[logs.length - 1].timestamp).getTime()
    return logs.filter((l) => {
      const t = new Date(l.timestamp).getTime()
      return Number.isFinite(t) && now - t <= 60000
    }).length
  }, [logs])

  // Data grafik: total_count terhadap waktu.
  const chartData = useMemo(
    () =>
      logs.map((l) => ({
        time: formatTime(l.timestamp),
        count: l.total_count,
      })),
    [logs],
  )

  const recentLogs = useMemo(() => logs.slice(-10).reverse(), [logs])

  return (
    <div
      style={{
        padding: '30px',
        fontFamily: 'Arial, sans-serif',
        backgroundColor: '#f4f6f8',
        minHeight: '100vh',
        boxSizing: 'border-box',
      }}
    >
      <div
        style={{
          display: 'flex',
          alignItems: 'baseline',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          gap: '10px',
        }}
      >
        <h2 style={{ margin: 0 }}>Dashboard Monitoring Botol (Bridge API)</h2>
        <div style={{ fontSize: '13px', color: '#666' }}>
          Sumber: <code>{API_URL}</code> | Auto-refresh {REFRESH_MS / 1000} detik
          {lastSync ? ` | Sinkron terakhir ${lastSync.toLocaleTimeString('id-ID')}` : ''}
        </div>
      </div>

      {error && (
        <div
          style={{
            marginTop: '16px',
            padding: '12px 16px',
            background: '#ffebee',
            color: '#c62828',
            borderRadius: '8px',
            fontSize: '14px',
          }}
        >
          {error} — pastikan <code>node bridge.js</code> berjalan di port 3001.
        </div>
      )}

      <div style={{ display: 'flex', gap: '20px', marginTop: '20px', flexWrap: 'wrap' }}>
        <div style={cardStyle}>
          <h3 style={{ marginTop: 0, color: '#555', fontSize: '15px' }}>Total Botol Terhitung</h3>
          <h1 style={{ color: '#1976d2', fontSize: '48px', margin: '10px 0' }}>{totalCount}</h1>
          <small style={{ color: '#888' }}>Nilai terakhir dari counter</small>
        </div>

        <div style={cardStyle}>
          <h3 style={{ marginTop: 0, color: '#555', fontSize: '15px' }}>Laju (60 detik terakhir)</h3>
          <h1 style={{ color: '#2e7d32', fontSize: '48px', margin: '10px 0' }}>
            {ratePerMinute}
          </h1>
          <small style={{ color: '#888' }}>botol / menit</small>
        </div>

        <div style={cardStyle}>
          <h3 style={{ marginTop: 0, color: '#555', fontSize: '15px' }}>Data Tersimpan</h3>
          <h1 style={{ color: '#6a1b9a', fontSize: '48px', margin: '10px 0' }}>{logs.length}</h1>
          <small style={{ color: '#888' }}>entri di data_log.json</small>
        </div>

        <div style={cardStyle}>
          <h3 style={{ marginTop: 0, color: '#555', fontSize: '15px' }}>Device / Update Terakhir</h3>
          <h1 style={{ color: '#333', fontSize: '30px', margin: '10px 0' }}>{deviceId}</h1>
          <small style={{ color: '#888' }}>
            {logs.length ? formatTime(logs[logs.length - 1].timestamp) : 'belum ada data'}
          </small>
        </div>
      </div>

      <div
        style={{
          marginTop: '24px',
          padding: '20px',
          background: '#fff',
          borderRadius: '10px',
          boxShadow: '0 2px 6px rgba(0,0,0,0.08)',
        }}
      >
        <h3 style={{ marginTop: 0 }}>Grafik Total Count</h3>
        {loading ? (
          <p style={{ color: '#888' }}>Memuat data...</p>
        ) : chartData.length === 0 ? (
          <p style={{ color: '#888' }}>Belum ada data untuk ditampilkan.</p>
        ) : (
          <ResponsiveContainer width="100%" height={340}>
            <LineChart data={chartData} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e0e0e0" />
              <XAxis dataKey="time" minTickGap={40} tick={{ fontSize: 12 }} />
              <YAxis tick={{ fontSize: 12 }} allowDecimals={false} />
              <Tooltip
                formatter={(value) => [`${value} botol`, 'Total']}
                labelFormatter={(label) => `Waktu: ${label}`}
              />
              <Line
                type="monotone"
                dataKey="count"
                stroke="#1976d2"
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>

      <div
        style={{
          marginTop: '24px',
          padding: '20px',
          background: '#fff',
          borderRadius: '10px',
          boxShadow: '0 2px 6px rgba(0,0,0,0.08)',
          overflowX: 'auto',
        }}
      >
        <h3 style={{ marginTop: 0 }}>10 Data Terakhir</h3>
        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '14px' }}>
          <thead>
            <tr style={{ textAlign: 'left', borderBottom: '2px solid #e0e0e0' }}>
              <th style={{ padding: '8px' }}>#</th>
              <th style={{ padding: '8px' }}>Device ID</th>
              <th style={{ padding: '8px' }}>Total Count</th>
              <th style={{ padding: '8px' }}>Timestamp</th>
            </tr>
          </thead>
          <tbody>
            {recentLogs.length === 0 ? (
              <tr>
                <td colSpan={4} style={{ padding: '12px', color: '#888' }}>
                  Belum ada data.
                </td>
              </tr>
            ) : (
              recentLogs.map((row, i) => (
                <tr key={`${row.timestamp}-${i}`} style={{ borderBottom: '1px solid #f0f0f0' }}>
                  <td style={{ padding: '8px', color: '#999' }}>{logs.length - i}</td>
                  <td style={{ padding: '8px' }}>{row.device_id}</td>
                  <td style={{ padding: '8px', fontWeight: 'bold' }}>{row.total_count}</td>
                  <td style={{ padding: '8px', color: '#555' }}>
                    {new Date(row.timestamp).toLocaleString('id-ID', { hour12: false })}
                  </td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>
    </div>
  )
}

export default App

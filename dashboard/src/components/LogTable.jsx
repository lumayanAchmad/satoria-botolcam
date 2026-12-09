import { useEffect, useMemo, useState } from 'react'
import { formatDate, formatDecimal, formatNumber, formatTime } from '../lib/format'

const PAGE_SIZE = 25
const FILTERS = [
  { id: 'ALL', label: 'Semua' },
  { id: 'GOOD', label: 'GOOD' },
  { id: 'NOTGOOD', label: 'NOTGOOD' },
]

function VerdictBadge({ value }) {
  if (value === 'GOOD') return <span className="badge badge-sm good">GOOD</span>
  if (value === 'NOTGOOD') return <span className="badge badge-sm bad">NOTGOOD</span>
  if (!value) return <span className="badge badge-sm neutral">TANPA STATUS</span>
  return <span className="badge badge-sm neutral">{value}</span>
}

export default function LogTable({ logs = [], scopeKey = 'auto', limit = 200 }) {
  const [filter, setFilter] = useState('ALL')
  const [visible, setVisible] = useState(PAGE_SIZE)

  useEffect(() => {
    setVisible(PAGE_SIZE)
  }, [filter, scopeKey])

  const counts = useMemo(
    () => ({
      ALL: logs.length,
      GOOD: logs.filter((row) => row.verdict === 'GOOD').length,
      NOTGOOD: logs.filter((row) => row.verdict === 'NOTGOOD').length,
    }),
    [logs],
  )

  const filtered = useMemo(
    () => (filter === 'ALL' ? logs : logs.filter((row) => row.verdict === filter)),
    [logs, filter],
  )

  const shown = filtered.slice(0, visible)
  const hasMore = filtered.length > visible

  return (
    <section className="panel log-panel">
      <div className="panel-header log-header">
        <div className="panel-heading">
          <h2>Log Deteksi</h2>
          <p>
            Transaksi botol terbaru · maksimal {formatNumber(limit)} baris terakhir dari bridge
          </p>
        </div>

        <div className="chip-group" role="group" aria-label="Filter status kualitas">
          {FILTERS.map((item) => (
            <button
              type="button"
              key={item.id}
              className={`chip ${filter === item.id ? 'active' : ''}`}
              onClick={() => setFilter(item.id)}
            >
              {item.label}
              <span className="chip-count">{formatNumber(counts[item.id])}</span>
            </button>
          ))}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="panel-body">
          <div className="empty-state">
            <p>{logs.length === 0 ? 'Belum ada riwayat deteksi.' : 'Tidak ada data pada filter ini.'}</p>
            <span>
              {logs.length === 0
                ? 'Jalankan publisher MQTT atau simulator untuk mulai mengisi dashboard.'
                : 'Coba pilih filter status lain.'}
            </span>
          </div>
        </div>
      ) : (
        <>
          <div className="table-wrap">
            <table className="log-table">
              <thead>
                <tr>
                  <th>Waktu</th>
                  <th>Botol / No.</th>
                  <th className="num">Total</th>
                  <th className="hide-sm">Masuk / Keluar</th>
                  <th>Status</th>
                  <th className="num">Laju</th>
                  <th className="num hide-md">FPS</th>
                  <th className="num hide-md">Latensi</th>
                </tr>
              </thead>
              <tbody>
                {shown.map((row, index) => (
                  <tr
                    key={`${row.timestamp}-${row.bottle_id ?? row.total_count}-${index}`}
                    className={row.verdict === 'NOTGOOD' ? 'row-bad' : ''}
                  >
                    <td>
                      <span className="cell-time">{formatTime(row.timestamp)}</span>
                      <span className="cell-date">{formatDate(row.timestamp)}</span>
                    </td>
                    <td>
                      <span className="cell-id">
                        {row.bottle_id ? row.bottle_id : `#${formatNumber(row.total_count)}`}
                      </span>
                    </td>
                    <td className="num strong">{formatNumber(row.total_count)}</td>
                    <td className="hide-sm">
                      <span className="io-pair">
                        <b>{formatNumber(row.in_count)}</b>
                        <span>/</span>
                        <b>{formatNumber(row.out_count)}</b>
                      </span>
                    </td>
                    <td>
                      <VerdictBadge value={row.verdict} />
                    </td>
                    <td className="num">
                      {formatDecimal(row.rate_per_min, 1)}
                      <span className="cell-unit">/mnt</span>
                    </td>
                    <td className="num hide-md">{formatDecimal(row.fps, 1)}</td>
                    <td className="num hide-md">
                      {formatDecimal(row.latency_ms, 0)}
                      <span className="cell-unit">ms</span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="table-footer">
            <span className="table-count">
              Menampilkan <b>{formatNumber(shown.length)}</b> dari{' '}
              <b>{formatNumber(filtered.length)}</b> baris
              {logs.length < limit ? ` · tersimpan ${formatNumber(logs.length)}` : ''}
            </span>
            {hasMore && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setVisible((current) => current + PAGE_SIZE)}
              >
                Muat {Math.min(PAGE_SIZE, filtered.length - visible)} baris lagi
              </button>
            )}
          </div>
        </>
      )}
    </section>
  )
}

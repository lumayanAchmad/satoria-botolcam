import { formatDecimal, formatNumber, formatPercent } from '../lib/format'

function MetricCell({ label, value, unit, children }) {
  return (
    <div className="kpi-cell">
      <span className="metric-label">{label}</span>
      <div className="metric-value-row">
        <span className="metric-value">{value}</span>
        {unit && <span className="metric-unit">{unit}</span>}
      </div>
      <div className="metric-foot">{children}</div>
    </div>
  )
}

export default function KpiCards({ totals }) {
  const good = typeof totals?.good_count === 'number' ? totals.good_count : null
  const notGood = typeof totals?.notgood_count === 'number' ? totals.notgood_count : null
  const qualityBase = (good ?? 0) + (notGood ?? 0)
  const yieldRate = totals?.yield_rate
  const defectRate = totals?.defect_rate
  const hasDefect = notGood !== null && notGood > 0

  return (
    <section className="kpi-strip" aria-label="Ringkasan indikator produksi">
      <MetricCell
        label="Total Produksi"
        value={formatNumber(totals?.total_count, '—')}
        unit="botol"
      >
        <span>
          IN: <b className="mono">{formatNumber(totals?.in_count)}</b>
        </span>
        <span className="dot-sep">•</span>
        <span>
          OUT: <b className="mono">{formatNumber(totals?.out_count)}</b>
        </span>
      </MetricCell>

      <MetricCell label="Lolos QC (Good)" value={formatNumber(good, '—')} unit="botol">
        <span className={`badge ${yieldRate === null || yieldRate === undefined ? 'neutral' : 'good'}`}>
          YIELD {formatPercent(yieldRate)}
        </span>
        <span className="metric-note">
          {qualityBase > 0 ? `${formatNumber(qualityBase)} diinspeksi` : 'Belum ada inspeksi'}
        </span>
      </MetricCell>

      <MetricCell
        label="Gagal Label (Notgood)"
        value={
          <span className={hasDefect ? 'value-bad' : undefined}>{formatNumber(notGood, '—')}</span>
        }
        unit="botol"
      >
        <span className={`badge ${hasDefect ? 'bad' : 'neutral'}`}>
          DEFECT {formatPercent(defectRate)}
        </span>
        <span className="metric-note">cacat label</span>
      </MetricCell>

      <MetricCell
        label="Throughput & Vision"
        value={formatDecimal(totals?.rate_per_min, 1, '—')}
        unit="botol/mnt"
      >
        <span>
          FPS <b className="mono">{formatDecimal(totals?.fps, 1)}</b>
        </span>
        <span className="dot-sep">•</span>
        <span>
          LAT <b className="mono">{formatDecimal(totals?.latency_ms, 0, '—')}</b> ms
        </span>
      </MetricCell>
    </section>
  )
}

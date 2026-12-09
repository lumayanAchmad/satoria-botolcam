import { formatNumber, formatPercent } from '../lib/format'

export default function QualityRatio({ totals }) {
  const good = typeof totals?.good_count === 'number' ? totals.good_count : 0
  const notGood = typeof totals?.notgood_count === 'number' ? totals.notgood_count : 0
  const inspected = good + notGood
  const yieldRate = totals?.yield_rate
  const defectRate = totals?.defect_rate

  const goodShare = inspected > 0 ? (good / inspected) * 100 : 0
  const badShare = inspected > 0 ? (notGood / inspected) * 100 : 0

  return (
    <section className="panel ratio-panel">
      <div className="panel-header">
        <div className="panel-heading">
          <h2>Rasio Kualitas</h2>
          <p>Distribusi hasil inspeksi kumulatif</p>
        </div>
        <span className={`badge ${inspected === 0 ? 'neutral' : 'good'}`}>
          YIELD {formatPercent(yieldRate)}
        </span>
      </div>

      <div className="panel-body">
        {inspected === 0 ? (
          <div className="empty-state">
            <p>Belum ada data kualitas.</p>
            <span>Publisher perlu mengirim good_count / notgood_count atau verdict.</span>
          </div>
        ) : (
          <div className="ratio">
            <div className="ratio-head">
              <div className="ratio-side">
                <span className="ratio-label">
                  <i className="legend-swatch good" /> GOOD
                </span>
                <span className="ratio-count">{formatNumber(good)}</span>
              </div>
              <div className="ratio-side is-right">
                <span className="ratio-label">
                  NOTGOOD <i className="legend-swatch bad" />
                </span>
                <span className="ratio-count">{formatNumber(notGood)}</span>
              </div>
            </div>

            <div
              className="ratio-track"
              role="img"
              aria-label={`GOOD ${formatPercent(yieldRate)} dan NOTGOOD ${formatPercent(defectRate)}`}
            >
              <span className="ratio-fill good" style={{ width: `${goodShare}%` }} />
              <span className="ratio-fill bad" style={{ width: `${badShare}%` }} />
            </div>

            <div className="ratio-foot">
              <span className="ratio-pct is-good">{formatPercent(yieldRate)} yield</span>
              <span className="metric-note">{formatNumber(inspected)} botol diinspeksi</span>
              <span className="ratio-pct is-bad">{formatPercent(defectRate)} defect</span>
            </div>
          </div>
        )}
      </div>
    </section>
  )
}

import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis } from 'recharts'
import { formatMinute, formatNumber } from '../lib/format'

function TrendTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null
  const point = payload[0].payload

  return (
    <div className="chart-tooltip">
      <div className="chart-tooltip-title">Pukul {point.label}</div>
      <div className="tooltip-row">
        <span className="legend-swatch good" /> GOOD
        <b>{formatNumber(point.good)}</b>
      </div>
      <div className="tooltip-row">
        <span className="legend-swatch bad" /> NOTGOOD
        <b>{formatNumber(point.notgood)}</b>
      </div>
      <div className="tooltip-row is-muted">
        Total botol
        <b>{formatNumber(point.total)}</b>
      </div>
    </div>
  )
}

export default function TrendChart({ trend = [], minutes = 30 }) {
  const data = trend.map((point) => ({
    ...point,
    label: formatMinute(point.minute),
  }))

  return (
    <section className="panel">
      <div className="panel-header">
        <div className="panel-heading">
          <h2>Tren Produksi</h2>
          <p>GOOD vs NOTGOOD per menit · {minutes} menit terakhir</p>
        </div>

        <div className="legend">
          <span className="legend-item">
            <i className="legend-swatch good" /> GOOD
          </span>
          <span className="legend-item">
            <i className="legend-swatch bad" /> NOTGOOD
          </span>
        </div>
      </div>

      {data.length === 0 ? (
        <div className="panel-body">
          <div className="empty-state">
            <p>Belum ada data tren.</p>
            <span>Data muncul setelah bridge menerima payload MQTT.</span>
          </div>
        </div>
      ) : (
        <div className="panel-body chart-wrap">
          <ResponsiveContainer width="100%" height={262}>
            <BarChart data={data} margin={{ top: 8, right: 4, left: 0, bottom: 0 }} barGap={2}>
              <CartesianGrid
                strokeDasharray="3 4"
                stroke="#E2E8F0"
                vertical={false}
              />
              <XAxis
                dataKey="label"
                tick={{ fill: '#64748B', fontSize: 10.5, fontFamily: 'var(--font-mono)' }}
                tickLine={false}
                axisLine={{ stroke: '#E2E6EC' }}
                tickMargin={8}
                minTickGap={24}
              />
              <Tooltip
                cursor={{ fill: '#F8FAFC' }}
                content={<TrendTooltip />}
              />
              <Bar
                dataKey="good"
                name="GOOD"
                fill="#10B981"
                radius={[2, 2, 0, 0]}
                maxBarSize={16}
                isAnimationActive={false}
              />
              <Bar
                dataKey="notgood"
                name="NOTGOOD"
                fill="#EF4444"
                radius={[2, 2, 0, 0]}
                maxBarSize={16}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  )
}

import { formatTime } from '../lib/format'

const CONNECTION_STATE = {
  live: { label: 'Live', hint: 'Streaming real-time via SSE' },
  polling: { label: 'Polling', hint: 'API terjangkau, menunggu stream SSE' },
  connecting: { label: 'Connecting', hint: 'Menghubungkan ke bridge API' },
  offline: { label: 'Offline', hint: 'Bridge API tidak terjangkau' },
}

const RANGE_OPTIONS = [15, 30, 60, 120]

export default function Header({
  summary,
  connection,
  lastSync,
  device,
  onDeviceChange,
  minutes,
  onMinutesChange,
  onExport,
  onReset,
}) {
  const devices = summary?.devices ?? []
  const mqttConnected = summary?.mqtt?.connected ?? null
  const connectionInfo = CONNECTION_STATE[connection] ?? CONNECTION_STATE.connecting
  const hasDeviceOption = devices.some((item) => item.device_id === device)

  const mqttLabel =
    mqttConnected === null
      ? 'MQTT —'
      : mqttConnected
        ? 'MQTT Connected'
        : 'MQTT Disconnected'

  return (
    <header className="topbar">
      <div className="topbar-inner">
        <div className="topbar-brand">
          <span className="brand-name">SATORIA</span>
          <span className="brand-sub">Bottle Vision / Production Telemetry</span>
        </div>

        <div className="topbar-status" title={connectionInfo.hint}>
          <span className={`status-dot ${connection}`} aria-hidden="true" />
          <span className={`status-live ${connection}`}>{connectionInfo.label}</span>
          <span className="status-sep">•</span>
          <span className={`status-meta ${mqttConnected === false ? 'is-bad' : ''}`}>{mqttLabel}</span>
          <span className="status-sync">Sync {formatTime(lastSync)}</span>
        </div>

        <div className="topbar-controls">
          <label className="field">
            <span className="field-label">Device</span>
            <select
              className="select select-device"
              value={device}
              onChange={(event) => onDeviceChange(event.target.value)}
            >
              <option value="auto">Auto (aktif terakhir)</option>
              <option value="all">Semua perangkat</option>
              {devices.map((item) => (
                <option key={item.device_id} value={item.device_id}>
                  {item.device_id}
                </option>
              ))}
              {!hasDeviceOption && device !== 'auto' && device !== 'all' && (
                <option value={device}>{device}</option>
              )}
            </select>
          </label>

          <label className="field">
            <span className="field-label">Rentang</span>
            <select
              className="select select-range"
              value={minutes}
              onChange={(event) => onMinutesChange(Number(event.target.value))}
            >
              {RANGE_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {option} menit
                </option>
              ))}
            </select>
          </label>

          <div className="topbar-actions">
            <button type="button" className="btn btn-secondary" onClick={onExport}>
              Export CSV
            </button>
            <button type="button" className="btn btn-primary" onClick={onReset}>
              Reset
            </button>
          </div>
        </div>
      </div>
    </header>
  )
}

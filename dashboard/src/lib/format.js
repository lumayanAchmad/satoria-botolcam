const numberFormatter = new Intl.NumberFormat('id-ID')

function toNumber(value) {
  if (value === null || value === undefined || value === '') return null
  const parsed = typeof value === 'number' ? value : Number(value)
  return Number.isFinite(parsed) ? parsed : null
}

export function formatNumber(value, fallback = '—') {
  const parsed = toNumber(value)
  return parsed === null ? fallback : numberFormatter.format(parsed)
}

export function formatDecimal(value, digits = 1, fallback = '—') {
  const parsed = toNumber(value)
  if (parsed === null) return fallback
  return parsed.toLocaleString('id-ID', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
}

export function formatPercent(value, digits = 1, fallback = '—') {
  const parsed = toNumber(value)
  if (parsed === null) return fallback
  return `${formatDecimal(parsed, digits)}%`
}

function toDate(value) {
  if (value === null || value === undefined || value === '') return null
  const date = value instanceof Date ? value : new Date(value)
  return Number.isNaN(date.getTime()) ? null : date
}

function pad(value) {
  return String(value).padStart(2, '0')
}

export function formatTime(value, fallback = '—') {
  const date = toDate(value)
  if (!date) return fallback
  return `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
}

export function formatDate(value, fallback = '—') {
  const date = toDate(value)
  if (!date) return fallback
  return date.toLocaleDateString('id-ID', {
    day: '2-digit',
    month: 'short',
    year: 'numeric',
  })
}

export function formatMinute(value, fallback = '') {
  const date = toDate(value)
  if (!date) return fallback
  return `${pad(date.getHours())}:${pad(date.getMinutes())}`
}

export function formatRelativeTime(value, now = Date.now(), fallback = '—') {
  const date = toDate(value)
  if (!date) return fallback

  const seconds = Math.max(0, Math.round((now - date.getTime()) / 1000))
  if (seconds < 5) return 'baru saja'
  if (seconds < 60) return `${seconds} dtk lalu`
  if (seconds < 3600) return `${Math.floor(seconds / 60)} mnt lalu`
  if (seconds < 86400) return `${Math.floor(seconds / 3600)} jam lalu`
  return `${Math.floor(seconds / 86400)} hr lalu`
}

export function percentOf(value, total) {
  const parsedValue = toNumber(value)
  const parsedTotal = toNumber(total)
  if (parsedValue === null || parsedTotal === null || parsedTotal <= 0) return null
  return (parsedValue / parsedTotal) * 100
}

import axios from 'axios'

const rawBase = import.meta.env.VITE_API_URL || 'http://localhost:3001'
export const API_BASE_URL = rawBase.replace(/\/+$/, '')

export const REFRESH_MS = 5000

function scopeParams(device) {
  const params = {}
  if (device && device !== 'auto') params.device = device
  return params
}

export async function fetchSummary({ device = 'auto', minutes = 30, limit = 200, signal } = {}) {
  const response = await axios.get(`${API_BASE_URL}/api/summary`, {
    params: { ...scopeParams(device), minutes, limit },
    timeout: 8000,
    signal,
  })
  return response.data
}

export async function resetLogs({ device = 'auto' } = {}) {
  const response = await axios.post(`${API_BASE_URL}/api/reset`, null, {
    params: scopeParams(device),
    timeout: 15000,
  })
  return response.data
}

export function buildExportUrl({ device = 'auto' } = {}) {
  const params = new URLSearchParams(scopeParams(device))
  const query = params.toString()
  return `${API_BASE_URL}/api/export${query ? `?${query}` : ''}`
}

export const STREAM_URL = `${API_BASE_URL}/api/stream`

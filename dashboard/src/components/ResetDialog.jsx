import { useEffect } from 'react'

export default function ResetDialog({ open, scopeLabel, onCancel, onConfirm, loading }) {
  useEffect(() => {
    if (!open) return undefined

    function handleKey(event) {
      if (event.key === 'Escape' && !loading) onCancel()
    }

    document.addEventListener('keydown', handleKey)
    const previousOverflow = document.body.style.overflow
    document.body.style.overflow = 'hidden'

    return () => {
      document.removeEventListener('keydown', handleKey)
      document.body.style.overflow = previousOverflow
    }
  }, [open, loading, onCancel])

  if (!open) return null

  return (
    <div
      className="modal-overlay"
      onMouseDown={(event) => {
        if (event.target === event.currentTarget && !loading) onCancel()
      }}
    >
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="reset-title">
        <button
          type="button"
          className="modal-close"
          onClick={onCancel}
          disabled={loading}
          aria-label="Tutup dialog"
        >
          ×
        </button>

        <span className="modal-kicker">Konfirmasi tindakan</span>
        <h2 id="reset-title">Reset data counter?</h2>
        <p className="modal-text">
          Seluruh riwayat produksi untuk cakupan <b>{scopeLabel}</b> akan dihapus dari bridge dan
          dashboard. Tindakan ini tidak dapat dibatalkan.
        </p>

        <p className="modal-note">
          {loading
            ? 'Menghapus data, mohon tunggu…'
            : 'Mode JSON akan membuat file backup otomatis sebelum data dihapus.'}
        </p>

        <div className="modal-actions">
          <button type="button" className="btn btn-secondary" onClick={onCancel} disabled={loading}>
            Batal
          </button>
          <button type="button" className="btn btn-primary" onClick={onConfirm} disabled={loading}>
            {loading ? 'Mereset…' : 'Ya, reset sekarang'}
          </button>
        </div>
      </div>
    </div>
  )
}

"""Logika murni untuk penghitungan botol yang melewati garis virtual.

Modul ini sengaja tidak mengimpor cv2/ultralytics agar bisa diuji cepat
tanpa menjalankan pipeline inferensi.
"""


def update_count(
    prev_x,
    centroid_x,
    line_x,
    already_counted=False,
    already_ignored=False,
):
    """Tentukan apakah satu track menambah hitungan pada frame ini.

    Fungsi murni: tidak mengubah state apa pun.

    Args:
        prev_x: centroid X pada frame sebelumnya; ``None`` jika track baru.
        centroid_x: centroid X pada frame ini.
        line_x: posisi garis virtual.
        already_counted: track sudah pernah dihitung.
        already_ignored: track sudah ditandai sebagai duplikat.

    Returns:
        tuple[bool, bool]: ``(counted_now, ignored_now)``.

    Aturan:
        * Track baru yang muncul di/kanan garis dianggap duplikat (ignored).
        * Track lama dihitung hanya saat menyeberang dari kiri ke kanan.
        * Satu track hanya dihitung sekali.
    """
    if already_counted or already_ignored:
        return False, False

    if prev_x is None:
        # Track baru: lahir di/kanan garis -> duplikat, jangan dihitung.
        if centroid_x >= line_x:
            return False, True
        return False, False

    # Track lama: hitung saat menyeberang kiri -> kanan.
    if prev_x < line_x and centroid_x >= line_x:
        return True, False

    return False, False


def prune_stale_tracks(
    frame_idx,
    last_seen_frame,
    prev_centroid_x,
    counted_ids,
    ignored_after_line,
    max_age=90,
):
    """Hapus state track yang tidak terlihat lebih dari ``max_age`` frame.

    Ini mencegah memory leak pada pipeline yang berjalan lama. Container yang
    diberikan diubah di tempat; fungsi mengembalikan jumlah track yang dipangkas.
    """
    stale_ids = [
        track_id
        for track_id, last_seen in last_seen_frame.items()
        if frame_idx - last_seen > max_age
    ]

    for track_id in stale_ids:
        last_seen_frame.pop(track_id, None)
        prev_centroid_x.pop(track_id, None)
        counted_ids.discard(track_id)
        ignored_after_line.discard(track_id)

    return len(stale_ids)

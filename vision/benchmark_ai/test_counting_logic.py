"""Unit test logika counting lintasan (tanpa dependency cv2/ultralytics).

Jalankan dari folder ini:
    python -m unittest test_counting_logic -v
"""

import unittest

from counting_logic import prune_stale_tracks, update_count


class UpdateCountTest(unittest.TestCase):
    LINE_X = 580.0

    def test_normal_bottle_crossing_left_to_right(self):
        # Frame pertama: botol masih di kiri garis.
        counted, ignored = update_count(
            prev_x=500.0, centroid_x=560.0, line_x=self.LINE_X
        )
        self.assertFalse(counted)
        self.assertFalse(ignored)

        # Frame berikutnya: menyeberang garis -> dihitung.
        counted, ignored = update_count(
            prev_x=560.0, centroid_x=590.0, line_x=self.LINE_X
        )
        self.assertTrue(counted)
        self.assertFalse(ignored)

        # Frame setelahnya: sudah di kanan -> tidak dihitung lagi.
        counted, ignored = update_count(
            prev_x=590.0,
            centroid_x=600.0,
            line_x=self.LINE_X,
            already_counted=True,
        )
        self.assertFalse(counted)
        self.assertFalse(ignored)

    def test_new_id_appearing_right_of_line_is_ignored(self):
        # ID baru di/kanan garis -> duplikat.
        counted, ignored = update_count(
            prev_x=None, centroid_x=600.0, line_x=self.LINE_X
        )
        self.assertFalse(counted)
        self.assertTrue(ignored)

        # ID baru di kiri garis tetap boleh diproses nanti.
        counted, ignored = update_count(
            prev_x=None, centroid_x=100.0, line_x=self.LINE_X
        )
        self.assertFalse(counted)
        self.assertFalse(ignored)

    def test_many_bottles_simultaneously(self):
        # (prev_x, centroid_x, already_counted, already_ignored)
        frame = [
            (500.0, 590.0, False, False),  # menyeberang -> count
            (560.0, 581.0, False, False),  # menyeberang -> count
            (100.0, 585.0, False, False),  # menyeberang -> count
            (590.0, 600.0, False, False),  # sudah di kanan -> tidak count
            (None, 620.0, False, False),  # lahir di kanan -> ignore
            (None, 200.0, False, False),  # lahir di kiri -> belum count
            (570.0, 580.0, False, False),  # tepat di garis -> count
        ]

        counted_total = 0
        ignored_total = 0
        for prev_x, centroid_x, already_counted, already_ignored in frame:
            counted, ignored = update_count(
                prev_x=prev_x,
                centroid_x=centroid_x,
                line_x=self.LINE_X,
                already_counted=already_counted,
                already_ignored=already_ignored,
            )
            counted_total += int(counted)
            ignored_total += int(ignored)

        self.assertEqual(counted_total, 4)
        self.assertEqual(ignored_total, 1)


class PruneStaleTracksTest(unittest.TestCase):
    def test_prunes_only_tracks_older_than_ttl(self):
        last_seen = {1: 10, 2: 50, 3: 100}
        prev_centroid_x = {1: 1.0, 2: 2.0, 3: 3.0}
        counted_ids = {1, 2}
        ignored_ids = {3}

        removed = prune_stale_tracks(
            frame_idx=145,
            last_seen_frame=last_seen,
            prev_centroid_x=prev_centroid_x,
            counted_ids=counted_ids,
            ignored_after_line=ignored_ids,
            max_age=90,
        )

        # Track 1: 145-10=135 > 90 -> dibuang.
        # Track 2: 145-50=95 > 90 -> dibuang.
        # Track 3: 145-100=45 -> dipertahankan.
        self.assertEqual(removed, 2)
        self.assertEqual(set(last_seen), {3})
        self.assertEqual(set(prev_centroid_x), {3})
        self.assertEqual(counted_ids, set())
        self.assertEqual(ignored_ids, {3})


if __name__ == "__main__":
    unittest.main()

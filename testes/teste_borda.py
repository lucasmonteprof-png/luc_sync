import unittest
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import geometry
from sync_engine import Engine, Line


class EdgeTests(unittest.TestCase):
    def test_first_edge_searches_inside_segment_for_matching_frames(self):
        engine = Engine("original", "portugues")
        engine.infoA = {"fps": 30.0}
        engine.infoB = {"fps": 30.0}
        engine.dur_a = 30.0
        engine.pool = ThreadPoolExecutor(2)

        def fake_frames(_side, t, n):
            times = t + np.arange(n, dtype=np.float32) / 30.0
            features = times[:, None, None, None]
            weights = np.ones((n, 1, 1), np.float32)
            return features, weights

        def fake_similarity(a, b):
            ta = a[0][:, 0, 0, 0]
            tb = b[0][:, 0, 0, 0]
            matched = np.abs(ta[:, None] - tb[None, :]) <= 0.75 / 30.0
            return (matched & (ta[:, None] >= 12.2)).astype(np.float32)

        try:
            with patch.object(engine, "_fine_frames", side_effect=fake_frames), \
                    patch.object(geometry, "fine_sim", side_effect=fake_similarity):
                result = engine._edge(10.0, 16.0, Line(1.0, 0.0), "first")
        finally:
            engine.pool.shutdown(wait=True)

        self.assertAlmostEqual(result, 12.2, delta=1 / 30)

    def test_short_match_needs_more_than_one_confirming_sequence(self):
        engine = Engine("original", "portugues")
        segment = {"ts": 10.0, "te": 20.0, "line_s": Line(1.0, 1500.0), "line_e": Line(1.0, 1500.0)}

        with patch.object(engine, "_precise", side_effect=[
                (1512.0, 0.9, 0.1), (1515.0, None, 0.0), (1518.0, None, 0.0)]):
            self.assertFalse(engine._sequence_supported(segment))

        with patch.object(engine, "_precise", side_effect=[
                (1512.0, 0.9, 0.1), (1515.0, 0.9, 0.1), (1518.0, 0.9, 0.1)]):
            self.assertTrue(engine._sequence_supported(segment))

    def test_rejected_coarse_segment_is_researched_as_an_out_of_order_fragment(self):
        engine = Engine("original", "portugues")
        rejected = [{"start": 10, "end": 20}, {"start": 21, "end": 30}]
        fragment = {"start": 10, "end": 30, "o_start": 1500.0, "o_end": 1500.0, "frag": True}

        def prepare(segment):
            segment.update(ts=2.0, te=6.2, line_s=Line(1.0, 1500.0), line_e=Line(1.0, 1500.0),
                           fine_s=True, fine_e=True)

        with patch("sync_engine.dense.find_fragments", return_value=[fragment]) as find, \
                patch.object(engine, "_frag_ok", return_value=True), \
                patch.object(engine, "_sequence_supported", return_value=False):
            result = engine._retry_rejected_fragments(
                rejected, None, None, None, None, 1.0, 100, prepare)

        self.assertEqual(find.call_args.args[4], [(10, 31)])
        self.assertEqual(result, [fragment])

    def test_unrecovered_part_gets_a_relaxed_search_before_becoming_a_hole(self):
        engine = Engine("original", "portugues")
        rejected = [{"start": 10, "end": 20}]
        fragment = {"start": 10, "end": 20, "o_start": 1500.0, "o_end": 1500.0, "frag": True}

        def prepare(segment):
            segment.update(ts=2.0, te=4.2, line_s=Line(1.0, 1500.0), line_e=Line(1.0, 1500.0),
                           fine_s=True, fine_e=True)

        with patch("sync_engine.dense.find_fragments", side_effect=[[], [fragment]]) as find, \
                patch.object(engine, "_frag_ok", return_value=True), \
                patch.object(engine, "_sequence_supported", return_value=False):
            result = engine._retry_rejected_fragments(
                rejected, None, None, None, None, 1.0, 100, prepare)

        self.assertEqual(find.call_count, 2)
        relaxed_options = {k: v for k, v in find.call_args.kwargs.items() if k != "progress"}
        self.assertEqual(relaxed_options, {"thr": 0.80, "topk": 8, "min_len": 2})
        self.assertEqual(find.call_args.args[4], [(10, 21)])
        self.assertEqual(result, [fragment])

    def test_verified_fragment_survives_ambiguous_fine_offset(self):
        engine = Engine("original", "portugues")
        fragment = {"frag": True, "fine_s": False, "fine_e": False}

        with patch.object(engine, "_sequence_supported", return_value=False) as sequence_supported:
            self.assertTrue(engine._segment_supported(fragment))
            sequence_supported.assert_not_called()


if __name__ == "__main__":
    unittest.main()

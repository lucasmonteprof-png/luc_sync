import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from gerar_sinteticos import FPS_NTSC, capitulos
from sync_engine import Engine


class ChapterGoldenTests(unittest.TestCase):
    def test_preview_and_recap_do_not_replace_main_chapter_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "capitulos"
            capitulos(case)
            a = case / "A.mp4"
            b1 = case / "B1.mkv"
            b2 = case / "B2.mkv"
            engine = Engine(str(a), [str(b1), str(b2)], 5)
            try:
                report = engine.run()
            finally:
                engine.pool.shutdown(wait=True)

        segments = sorted(report.segments, key=lambda segment: segment["a0"])
        self.assertEqual(len(segments), 2)

        split = 5694 / FPS_NTSC
        end = 10789 / FPS_NTSC
        self.assertAlmostEqual(segments[0]["a0"], 0.0, delta=0.2)
        self.assertAlmostEqual(segments[0]["a1"], split, delta=0.2)
        self.assertAlmostEqual(segments[1]["a0"], split, delta=0.2)
        self.assertAlmostEqual(segments[1]["a1"], end, delta=0.2)

        first_path, first_time = report.locate_b(segments[0]["v"] * segments[0]["a0"] + segments[0]["c"])
        second_path, second_time = report.locate_b(segments[1]["v"] * segments[1]["a0"] + segments[1]["c"])
        self.assertEqual(Path(first_path), b1)
        self.assertEqual(Path(second_path), b2)
        self.assertAlmostEqual(first_time, 150 / FPS_NTSC, delta=0.2)
        self.assertAlmostEqual(second_time, 390 / FPS_NTSC, delta=0.2)


if __name__ == "__main__":
    unittest.main()

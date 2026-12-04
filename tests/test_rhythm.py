import unittest

from rhythm.chart import Chart, Note, generate
from rhythm.detect import detect_notes
from rhythm.render import Field
from rhythm.sched import Scheduler, Windows, judge
from rhythm.sim import SimConfig, run
from rhythm.track import Tracker


class ChartTest(unittest.TestCase):
    def test_generate_deterministic(self):
        a = generate(bpm=150, bars=2, seed=9)
        b = generate(bpm=150, bars=2, seed=9)
        self.assertEqual([(n.lane, n.t) for n in a.notes], [(n.lane, n.t) for n in b.notes])

    def test_lanes_in_range(self):
        c = generate(bpm=160, bars=4, lanes=7, seed=1)
        self.assertTrue(all(0 <= n.lane < 7 for n in c.notes))
        self.assertEqual(c.lanes, 7)

    def test_sorted(self):
        c = generate(bars=3, seed=2)
        ts = [n.t for n in c.notes]
        self.assertEqual(ts, sorted(ts))

    def test_json_roundtrip(self):
        c = generate(bars=2, seed=4)
        c2 = Chart.from_json(c.to_json())
        self.assertEqual(len(c2.notes), len(c.notes))
        self.assertEqual(c2.lanes, c.lanes)


class RenderDetectTest(unittest.TestCase):
    def test_note_position_matches_formula(self):
        field = Field(lanes=4)
        chart = Chart(lanes=4, notes=[Note(1, 2.0)])
        t, scroll = 1.85, 620.0
        rgb = field.render(chart, t, scroll)
        blobs = detect_notes(rgb, field.width, field.height, field)
        self.assertEqual(len(blobs), 1)
        self.assertEqual(blobs[0].lane, 1)
        expect = field.judge_y + scroll * (t - 2.0)
        self.assertAlmostEqual(blobs[0].y_bottom, expect, delta=1.0)

    def test_multiple_notes_separate(self):
        field = Field(lanes=4)
        chart = Chart(lanes=4, notes=[Note(0, 2.0), Note(0, 1.85), Note(0, 1.70)])
        rgb = field.render(chart, 1.6, 300.0)
        blobs = detect_notes(rgb, field.width, field.height, field)
        self.assertEqual(len([b for b in blobs if b.lane == 0]), 3)

    def test_note_off_screen_not_detected(self):
        field = Field(lanes=4)
        chart = Chart(lanes=4, notes=[Note(0, 9.0)])
        rgb = field.render(chart, 1.0, 400.0)
        self.assertEqual(detect_notes(rgb, field.width, field.height, field), [])


class TrackerTest(unittest.TestCase):
    def test_scroll_calibration(self):
        field = Field(lanes=4)
        chart = Chart(lanes=4, notes=[Note(1, 2.0)])
        true_scroll = 500.0
        tr = Tracker(field, scroll_init=800.0)  # 故意猜错 60%
        t = 1.68
        for _ in range(12):
            rgb = field.render(chart, t, true_scroll)
            blobs = detect_notes(rgb, field.width, field.height, field)
            tracks = tr.update(t, blobs)
            t += 1 / 60
        self.assertAlmostEqual(tr.scroll, true_scroll, delta=25.0)
        live = [x for x in tracks if x.lane == 1]
        self.assertTrue(live)
        self.assertAlmostEqual(live[0].t_hit, 2.0, delta=0.02)


class SchedTest(unittest.TestCase):
    def test_windows(self):
        w = Windows()
        self.assertEqual(judge(0.004, w), "PERFECT")
        self.assertEqual(judge(0.04, w), "GREAT")
        self.assertEqual(judge(0.07, w), "GOOD")
        self.assertEqual(judge(0.09, w), "BAD")
        self.assertEqual(judge(0.2, w), "MISS")

    def test_lead_shifts_emission_earlier(self):
        field = Field(lanes=4)
        chart = Chart(lanes=4, notes=[Note(0, 1.0)])
        a: list[float] = []
        b: list[float] = []
        for lead, sink in ((0.0, a), (0.03, b)):
            tr = Tracker(field, scroll_init=500.0)
            s = Scheduler(lead=lead)
            t = 0.6
            while t < 1.05:
                blobs = detect_notes(field.render(chart, t, 500.0), field.width, field.height, field)
                for tap in s.poll(t, tr.update(t, blobs)):
                    sink.append(tap.issued_at)
                t += 1 / 60
        self.assertTrue(a and b)
        self.assertLess(b[0], a[0])


class RhythmSimTest(unittest.TestCase):
    def test_deterministic(self):
        c = generate(bars=3, seed=5)
        r1 = run(c, SimConfig(latency_ms=16))
        r2 = run(c, SimConfig(latency_ms=16))
        self.assertEqual(r1.metrics(), r2.metrics())

    def test_lead_compensation_wins(self):
        c = generate(bars=4, seed=6)
        good = run(c, SimConfig(latency_ms=66)).metrics()
        naive = run(c, SimConfig(latency_ms=66, lead_ms=0.0)).metrics()
        self.assertGreater(good["accuracy"], naive["accuracy"] + 10)
        self.assertGreater(good["perfect"], naive["perfect"])

    def test_jitter_hurts(self):
        c = generate(bars=4, seed=6)
        clean = run(c, SimConfig(latency_ms=16, jitter_ms=0)).metrics()
        noisy = run(c, SimConfig(latency_ms=16, jitter_ms=35)).metrics()
        self.assertGreater(clean["accuracy"], noisy["accuracy"])


if __name__ == "__main__":
    unittest.main()

import unittest

from lvc.control import ControllerConfig, PatternEstimator, RecoilController, RecoilPattern
from lvc.detect import BlobDetector, Detection, connected_components, select_target
from lvc.loop import ClosedLoop, LoopConfig
from lvc.range import RangeWorld
from lvc.bridge import NullInjector, SyntheticSource
from lvc.sim import SimConfig, ak_pattern, find_instability_threshold, run_sim


class DetectTest(unittest.TestCase):
    def test_finds_all_targets(self):
        world = RangeWorld(seed=3, n_targets=3)
        frame = world.render()
        dets = BlobDetector().detect(frame, world.width, world.height)
        self.assertEqual(len(dets), 3)
        for t in world.targets:
            near = [d for d in dets if abs(d.x - t.x) < 6 and abs(d.y - t.y) < 6]
            self.assertTrue(near, f"目标 ({t.x:.1f},{t.y:.1f}) 没被检出")

    def test_connected_components_bbox(self):
        w, h = 10, 10
        mask = bytearray(w * h)
        for y in (2, 3):
            for x in (4, 5, 6):
                mask[y * w + x] = 1
        comps = connected_components(mask, w, h, min_area=1)
        self.assertEqual(len(comps), 1)
        c = comps[0]
        self.assertEqual((c.w, c.h), (3.0, 2.0))
        self.assertAlmostEqual(c.x, 5.0)
        self.assertAlmostEqual(c.y, 2.5)

    def test_select_nearest(self):
        dets = [Detection(100, 100, 10, 10), Detection(10, 10, 10, 10)]
        self.assertEqual(select_target(dets, 12, 12).x, 10)

    def test_empty(self):
        self.assertIsNone(select_target([], 0, 0))


class ControlTest(unittest.TestCase):
    def test_feedforward_delivers_pattern_total(self):
        pattern = RecoilPattern([(0.0, 5.0)] * 10)
        ctrl = RecoilController(pattern)
        total = 0.0
        ctrl.note_shots(10)
        for _ in range(120):  # 2 秒
            total += ctrl.update(1 / 60, (0.0, 0.0))[1]
        self.assertAlmostEqual(total, 50.0, delta=2.0)

    def test_closed_loop_pulls_error_to_zero(self):
        ctrl = RecoilController(RecoilPattern([]), ControllerConfig(max_speed=1e6))
        err = 20.0
        for _ in range(180):
            cmd = ctrl.update(1 / 60, (0.0, err))[1]
            err -= cmd
        self.assertLess(abs(err), 1.5)

    def test_integral_windup_is_limited(self):
        ctrl = RecoilController(RecoilPattern([]), ControllerConfig(integral_limit=5.0))
        for _ in range(600):
            ctrl.update(1 / 60, (0.0, 100.0))
        self.assertLessEqual(abs(ctrl._i_y), 5.0 + 1e-9)


class EstimatorTest(unittest.TestCase):
    def test_recovers_known_step(self):
        # 构造：每 0.2s 打一发，每发让误差 +6px
        shots = [0.2, 0.4, 0.6]
        samples = []
        err = 0.0
        t = 0.0
        while t <= 0.9:
            if any(abs(t - s) < 1e-9 for s in shots):
                err += 6.0
            samples.append((t, 0.0, err))
            t = round(t + 0.01, 3)
        est = PatternEstimator().fit(samples, shots)
        self.assertEqual(len(est), 3)
        for dx, dy in est.steps:
            self.assertAlmostEqual(dy, -6.0, delta=1.5)

    def test_empty_input(self):
        est = PatternEstimator().fit([], [])
        self.assertEqual(len(est), 0)


class SimTest(unittest.TestCase):
    def test_compensation_beats_none_when_latency_is_low(self):
        good = run_sim(SimConfig(latency_ms=16.0, compensation=True)).metrics
        base = run_sim(SimConfig(latency_ms=16.0, compensation=False)).metrics
        self.assertLess(good["rms_err"], base["rms_err"] / 5)

    def test_high_latency_degrades(self):
        slow = run_sim(SimConfig(latency_ms=100.0, compensation=True)).metrics
        fast = run_sim(SimConfig(latency_ms=16.0, compensation=True)).metrics
        self.assertGreater(slow["rms_err"], fast["rms_err"] * 5)

    def test_threshold_is_reported(self):
        thr = find_instability_threshold()
        self.assertIn("baseline_rms", thr)
        if thr["threshold_ms"] is not None:
            self.assertGreater(thr["threshold_ms"], 20.0)

    def test_deterministic(self):
        a = run_sim(SimConfig(seed=5)).err
        b = run_sim(SimConfig(seed=5)).err
        self.assertEqual(a, b)


class LoopTest(unittest.TestCase):
    def test_closed_loop_hits_targets(self):
        world = RangeWorld(seed=1)
        inj = NullInjector()
        loop = ClosedLoop(
            world,
            SyntheticSource(world),
            BlobDetector(),
            RecoilController(ak_pattern()),
            inj,
            LoopConfig(steps=200),
        )
        res = loop.run()
        m = res.metrics()
        self.assertGreater(m["fires"], 5)
        self.assertGreater(m["hit_rate"], 0.5)
        self.assertEqual(len(inj.moves), m["steps"])


if __name__ == "__main__":
    unittest.main()

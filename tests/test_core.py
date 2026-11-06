"""판정·상태 머신·기하·오차 모델 단위 시험. 실행: python -m unittest discover -s tests"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import laptimer  # noqa: F401,E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import synth  # noqa: E402
from laptimer.config import ColorConfig, Config, DecisionConfig, DiffConfig, LineConfig, TimingConfig  # noqa: E402
from laptimer.detector import (Detection, LineDetector, auto_color_range, bgr_to_hsv,  # noqa: E402
                               hsv_in_range, longest_run)
from laptimer.error_model import lap_time_error, occlusion_offset  # noqa: E402
from laptimer.geometry import ShiftMonitor, build_layout, ends_and_middle, order_quad, snap_to_tape  # noqa: E402
from laptimer.timing import LapTimer, QualifyingClock, State  # noqa: E402


def det(occluded: bool, intact: bool | None = None, ratio: float | None = None) -> Detection:
    n = 10
    return Detection(np.ones(n, bool), np.ones(n, bool), np.zeros(n), ratio if ratio is not None else
                     (0.3 if occluded else 0.0), 3 if occluded else 0, 0 if occluded else -1,
                     occluded, (not occluded) if intact is None else intact)


class GeometryTest(unittest.TestCase):
    """선 배치와 보정 기하: 꼭짓점 정렬, 샘플점 위치, 테이프 중심 맞추기, 보정 화면의 클릭 처리."""

    def test_order_quad_is_click_order_independent(self):
        ref = order_quad(synth.TAPE)
        for k in range(4):
            for pts in (synth.TAPE[k:] + synth.TAPE[:k], (synth.TAPE[k:] + synth.TAPE[:k])[::-1]):
                np.testing.assert_allclose(order_quad(pts), ref)
        # 끝 A가 왼쪽, p0-p1이 짧은 변
        self.assertLess(ref[:2, 0].mean(), ref[2:, 0].mean())
        self.assertLess(np.linalg.norm(ref[0] - ref[1]), np.linalg.norm(ref[1] - ref[2]))

    def test_quad_samples_inside_tape(self):
        line = LineConfig(mode="quad", points=[list(p) for p in synth.TAPE], num_samples=32, side_px=3)
        lay = build_layout(line, (synth.W, synth.H))
        self.assertEqual(lay.xs.shape, (32, 15))
        self.assertEqual(lay.n_core, 9)
        bg = synth.background()
        core = bg[lay.ys[:, :9], lay.xs[:, :9]]
        side = bg[lay.ys[:, 9:], lay.xs[:, 9:]]
        self.assertTrue((core[..., 2] > 150).all(), "core 점은 모두 빨간 테이프 위")
        self.assertTrue((side[..., 2] < 150).all(), "side 점은 모두 바닥 위")
        # 길이 방향 균일 간격(영상이 거의 평행사변형이라 영상 간격도 거의 균일)
        gaps = np.linalg.norm(np.diff(lay.centers, axis=0), axis=1)
        self.assertLess(gaps.std() / gaps.mean(), 0.02)

    def test_polyline_and_snap(self):
        # 화면에서 폭 3px인 검은 테이프. 중심선은 (100,207)→(540,195)
        bg = np.full((synth.H, synth.W, 3), 150, np.uint8)
        cv2.line(bg, (100, 207), (540, 195), (30, 30, 30), 3, cv2.LINE_AA)
        rough = [[110, 210.5], [320, 197.5], [530, 198.5]]   # 3px 안팎으로 어긋나게 찍은 점
        snapped = np.array(snap_to_tape(bg, rough, radius=6))
        expect = 207 - (snapped[:, 0] - 100) * 12 / 440
        np.testing.assert_allclose(snapped[:, 1], expect, atol=0.6)
        line = LineConfig(mode="polyline", points=snapped.tolist(), num_samples=40, half_width_px=0.5, side_px=4)
        lay = build_layout(line, (synth.W, synth.H))
        self.assertTrue((bg[lay.ys[:, :lay.n_core], lay.xs[:, :lay.n_core]] < 100).all(), "core는 테이프 위")
        self.assertTrue((bg[lay.ys[:, lay.n_core:], lay.xs[:, lay.n_core:]] > 140).all(), "side는 바닥 위")

    def test_ends_and_middle(self):
        # 예전 7점 보정 → 양 끝 + 선 길이의 절반 지점
        seven = [[311, 329], [367, 318], [422, 310], [491, 300], [544, 292], [586, 285], [609, 282]]
        p = np.array(ends_and_middle(seven))
        self.assertEqual(len(p), 3)
        np.testing.assert_allclose(p[[0, 2]], [[311, 329], [609, 282]])
        seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
        self.assertAlmostEqual(seg[0], seg[1], delta=2.0)
        # 세 점을 아무 순서로 찍어도 [왼쪽 끝, 가운데, 오른쪽 끝]
        for order in ([2, 0, 1], [1, 2, 0], [0, 2, 1]):
            pts = [[[100, 200], [300, 190], [500, 180]][i] for i in order]
            self.assertEqual(ends_and_middle(pts), [[100, 200], [300, 190], [500, 180]])
        self.assertEqual(ends_and_middle([[500, 180], [100, 200]]), [[100, 200], [500, 180]])
        self.assertEqual(ends_and_middle([[100, 200]]), [[100, 200]])

    def test_calibrate_click_adds_middle(self):
        import calibrate
        bg = np.full((synth.H, synth.W, 3), 150, np.uint8)
        cv2.line(bg, (100, 207), (540, 195), (30, 30, 30), 3, cv2.LINE_AA)
        cfg = Config()
        cfg.line.mode = "polyline"
        pts: list = []
        for x, y in ((530, 197.5), (110, 205.0)):   # 테이프 중심에서 2px쯤 어긋나게 찍은 양 끝
            self.assertEqual(calibrate.add_point(cfg, pts, x, y), len(pts) - 1)
            calibrate.finish_point(cfg, pts, bg, added=True)
        self.assertEqual(len(pts), 3, "양 끝을 찍으면 가운데 점이 자동으로 들어감")
        p = np.array(pts)
        self.assertTrue(p[0, 0] < p[1, 0] < p[2, 0], "[왼쪽 끝, 가운데, 오른쪽 끝]")
        np.testing.assert_allclose(p[:, 1], 207 - (p[:, 0] - 100) * 12 / 440, atol=0.6)  # 세 점 모두 테이프 중심
        self.assertIsNone(calibrate.add_point(cfg, pts, 320, 300), "세 점까지만")
        # 선 끝 바로 위에 어두운 덕트가 붙어 있고, 끝점을 덕트 쪽으로 2px 어긋나게 찍어도 테이프 중심으로
        duct = bg.copy()
        cv2.rectangle(duct, (522, 180), (560, 192), (20, 20, 20), -1)
        snapped = np.array(snap_to_tape(duct, [[110, 205.0], [320, 199.5], [530, 193.3]]))
        np.testing.assert_allclose(snapped[:, 1], 207 - (snapped[:, 0] - 100) * 12 / 440, atol=0.6)
        # 손으로 옮긴 점은 다시 맞추지 않는다
        pts[1] = [320, 199.0]
        calibrate.finish_point(cfg, pts, bg, added=False)
        self.assertEqual(pts[1], [320, 199.0])


class ShiftMonitorTest(unittest.TestCase):
    """카메라 밀림 측정: 잡음만 있으면 0에 가깝고, 장면을 옮기면 옮긴 양을 잰다."""

    def test_detects_camera_shift(self):
        bg = synth.background()
        line = LineConfig(mode="quad", points=[list(p) for p in synth.TAPE], num_samples=32)
        mon = ShiftMonitor(bg, build_layout(line, (synth.W, synth.H)))
        dx, dy, resp = mon.measure(synth.frame_at(bg, 0, 4, 300, noise_seed=2))  # 같은 위치(잡음만)
        self.assertLess(np.hypot(dx, dy), 0.5)
        shifted = np.roll(np.roll(bg, 3, axis=0), -1, axis=1)                   # dy +3, dx -1
        dx, dy, resp = mon.measure(shifted)
        self.assertAlmostEqual(dx, -1, delta=0.3)
        self.assertAlmostEqual(dy, 3, delta=0.3)
        self.assertGreater(resp, 0.3)


class DetectorTest(unittest.TestCase):
    """선 가림 판정: 색 범위, 측면 샘플, 계속 가려진 샘플 제외, 1 px 흔들림, 흩어진 잡음."""

    def test_hue_wrap(self):
        c = ColorConfig(h_lo=170, h_hi=10, s_lo=50, v_lo=50)
        hsv = np.array([[175, 200, 200], [5, 200, 200], [90, 200, 200], [5, 20, 200]])
        self.assertEqual(hsv_in_range(hsv, c).tolist(), [True, True, False, False])

    def test_longest_run(self):
        self.assertEqual(longest_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)), (3, 4))
        self.assertEqual(longest_run(np.zeros(5, bool)), (0, -1))

    def test_auto_color_range(self):
        red = bgr_to_hsv(np.array([[40, 40, 200], [30, 20, 190], [60, 50, 210]], np.float32))
        rng = auto_color_range(red)
        self.assertGreater(rng["h_lo"], rng["h_hi"], "빨강은 0/180 경계를 넘는 범위")
        self.assertTrue(hsv_in_range(red, ColorConfig(**rng)).all())
        black = bgr_to_hsv(np.array([[30, 30, 32], [25, 26, 25]], np.float32))
        rng = auto_color_range(black)
        self.assertEqual((rng["h_lo"], rng["h_hi"]), (0, 179))
        self.assertTrue(hsv_in_range(black, ColorConfig(**rng)).all())
        self.assertFalse(hsv_in_range(bgr_to_hsv(np.array([[150, 150, 150]], np.float32)), ColorConfig(**rng))[0])
        # 녹색 틴트가 낀 검은 테이프(WB를 고정했을 때): 어두운 픽셀의 H·S는 흔들리므로 밝기로만 판정
        tinted = bgr_to_hsv(np.array([[30, 45, 28], [22, 31, 20], [40, 52, 36]], np.float32))
        rng = auto_color_range(tinted)
        self.assertEqual((rng["h_lo"], rng["h_hi"], rng["s_lo"], rng["s_hi"]), (0, 179, 0, 255))
        self.assertTrue(hsv_in_range(bgr_to_hsv(np.array([[25, 25, 60]], np.float32)), ColorConfig(**rng))[0])

    def _detector(self, side_px=3.0):
        bg = synth.background()
        line = LineConfig(mode="quad", points=[list(p) for p in synth.TAPE], num_samples=64, side_px=side_px)
        lay = build_layout(line, (synth.W, synth.H))
        hsv = bgr_to_hsv(LineDetector(lay, ColorConfig(), DiffConfig(), DecisionConfig(), bg).core_color(bg))
        return bg, LineDetector(lay, ColorConfig(**auto_color_range(hsv)), DiffConfig(threshold=40),
                                DecisionConfig(), bg)

    def test_empty_line_is_intact_and_car_occludes(self):
        bg, d = self._detector()
        r = d.process(synth.frame_at(bg, 0, 4, 300, noise_seed=1))
        self.assertTrue(r.intact)
        self.assertFalse(r.occluded)
        r = d.process(synth.frame_at(bg, 2.0, 4, 300))   # 차량이 선 위
        self.assertTrue(r.occluded)
        self.assertGreaterEqual(r.max_run, 5)

    def test_same_color_car_caught_by_side_samples(self):
        """테이프와 같은 색의 차량: core만 보면 놓치고, side 샘플이 있으면 잡는다."""
        for side_px, expect in ((0.0, False), (3.0, True)):
            bg, d = self._detector(side_px)
            r = d.process(synth.frame_at(bg, 2.0, 4, 300, car_bgr=(40, 40, 200)))
            self.assertEqual(r.occluded, expect, f"side_px={side_px}")

    def test_stuck_samples_masked_but_stopped_car_is_not(self):
        bg, d = self._detector()
        d.decision.stuck_s = 1.0
        img = bg.copy()
        for i in (62, 63):  # 덕트가 밀려 선 끝 샘플 두 개를 덮은 상황
            x, y = d.layout.centers[i].astype(int)
            img[y - 15:y + 15, x - 2:x + 3] = 60
        r = d.process(img, 0.0)
        self.assertFalse(r.intact)
        self.assertFalse(r.occluded)
        d.process(img, 1.2)                          # 1초 넘게 계속 가려짐 → 다음 프레임부터 제외
        r = d.process(img, 1.3)
        self.assertEqual(np.flatnonzero(r.masked).tolist(), [62, 63])
        self.assertTrue(r.intact)
        r = d.process(bg, 1.4)                       # 다시 보이면 즉시 복귀
        self.assertFalse(r.masked.any())

        car = synth.frame_at(bg, 2.0, 4, 300)        # 선 위에 멈춘 차는 제외하지 않는다
        for t in np.arange(2.0, 5.0, 0.1):
            r = d.process(car, t)
            self.assertTrue(r.occluded)
        self.assertFalse(r.masked.any())

    def test_one_pixel_jitter_tolerated_but_cars_detected(self):
        """강한 경계(덕트·덮개 가장자리)가 많은 바닥에서 화면이 1px 흔들려도 가림으로 보지 않는다."""
        yy, xx = np.mgrid[:synth.H, :synth.W]
        bg = np.where(((xx // 2 + yy // 2) % 2 == 0)[..., None], 200, 60).astype(np.uint8).repeat(3, axis=2)
        cv2.fillConvexPoly(bg, np.array(synth.TAPE, np.int32), (40, 40, 200))
        line = LineConfig(mode="quad", points=[list(p) for p in synth.TAPE], num_samples=64, side_px=3)
        lay = build_layout(line, (synth.W, synth.H))
        shaken = np.roll(bg, 1, axis=1)
        for tol, expect_hidden in ((0, True), (1, False)):
            d = LineDetector(lay, ColorConfig(enabled=False), DiffConfig(threshold=40, tolerance_px=tol),
                             DecisionConfig(), bg)
            self.assertEqual(d.process(shaken).occluded_ratio > 0.5, expect_hidden, f"tolerance_px={tol}")
        for car in ((30, 30, 30), (255, 255, 255)):     # 범위 밖 색의 차량은 그대로 잡는다
            self.assertTrue(d.process(synth.frame_at(bg, 2.0, 4, 300, car_bgr=car)).occluded)

    def test_scattered_noise_does_not_trigger(self):
        """선 위 여기저기 흩어진 몇 픽셀 잡음은 비율·연속 구간 조건 때문에 가려짐이 아니다."""
        bg, d = self._detector()
        rng = np.random.default_rng(3)
        for _ in range(50):
            img = bg.copy()
            for i in rng.choice(np.arange(0, d.layout.n, 2), 6, replace=False):  # 서로 붙지 않은 샘플 6곳
                x, y = d.layout.centers[i].astype(int)
                img[y:y + 2, x:x + 2] = 255
            r = d.process(img)
            self.assertGreaterEqual(r.occluded_ratio, d.decision.min_occluded_ratio)  # 비율만으로는 넘지만
            self.assertFalse(r.occluded)                                              # 구간이 짧아 무시


class TimingTest(unittest.TestCase):
    """통과·랩 상태 머신(IDLE → ARMED → LOCKOUT). 영상 대신 판정 결과(det)를 프레임마다 직접 넣는다."""

    def setUp(self):
        self.timer = LapTimer(DecisionConfig(arm_frames=3), TimingConfig(lockout_s=1.0, long_occlusion_warn_s=0.5))
        self.t = 0.0
        self.idx = 0

    def feed(self, d: Detection, n: int = 1, dt: float = 0.01):
        evs = []
        for _ in range(n):
            evs += self.timer.update(self.idx, self.t, d, 0.0)
            self.t += dt
            self.idx += 1
        return evs

    def start_session_timer(self):
        self.timer = LapTimer(DecisionConfig(arm_frames=3), TimingConfig(lockout_s=1.0, long_occlusion_warn_s=0.5),
                              start_lap=True)

    def test_arm_cross_lockout(self):
        self.feed(det(True), 5)                    # ARMED 전에 가려지면 기록하지 않음
        self.assertEqual(self.timer.state, State.IDLE)
        self.assertEqual(self.timer.crossings, [])
        self.feed(det(False), 3)
        self.assertEqual(self.timer.state, State.ARMED)
        t_cross = self.t
        evs = self.feed(det(True), 20)             # 0.2초 동안 가려짐 → 통과 1회
        self.assertEqual([e.kind for e in evs], ["crossing"])
        self.assertAlmostEqual(self.timer.crossings[0].t, t_cross)
        self.assertAlmostEqual(self.timer.crossings[0].t_prev, t_cross - 0.01)
        self.feed(det(False), 30)                  # LOCKOUT 중 깜빡임은 무시
        self.feed(det(True), 2)
        self.assertEqual(len(self.timer.crossings), 1)
        self.feed(det(False), 60)                  # LOCKOUT(1초) 끝나고 다시 ARMED
        self.assertEqual(self.timer.state, State.ARMED)
        self.feed(det(True), 3)
        self.assertEqual(len(self.timer.crossings), 2)

    def test_rec_start_starts_lap_1_and_locks(self):
        """세션 기록 시작이 통과 #1(첫 랩 출발)이고, 그 뒤 lockout_s 동안은 선을 지나도 세지 않는다."""
        self.start_session_timer()
        evs = self.feed(det(False), 50)            # 선 바로 뒤에서 0.5초 대기
        self.assertEqual([e.kind for e in evs if e.kind == "crossing"], ["crossing"])
        c = self.timer.crossings[0]
        self.assertTrue(c.rec_start)
        self.assertEqual((c.n, c.t, c.frame_idx), (1, 0.0, 0))
        self.assertEqual(self.timer.state, State.LOCKOUT)
        self.feed(det(True), 20)                   # 출발하며 선을 지남(잠금 1초 안) → 세지 않음
        self.feed(det(False), 1000)                # 한 바퀴
        self.assertEqual((len(self.timer.crossings), self.timer.state), (1, State.ARMED))
        t_end = self.t
        self.feed(det(True), 3)
        laps = self.timer.laps()
        self.assertEqual(len(laps), 1)
        self.assertAlmostEqual(laps[0].time, t_end)
        self.assertFalse(laps[0].counted)          # 정지 출발 랩이므로 최고 랩에서는 빠짐
        self.assertIn("기록 시작", laps[0].note)
        self.assertFalse(self.timer.crossings[1].rec_start)

    def test_rec_start_with_car_on_line(self):
        """차량을 선 위에 세워 두고 시작해도 같다. 선을 떠나 한 바퀴 돌아오면 랩 1."""
        self.start_session_timer()
        self.feed(det(True), 150)                  # 선 위에서 1.5초 대기(잠금 1초가 지나도 추가 통과 없음)
        self.assertEqual((len(self.timer.crossings), self.timer.state), (1, State.IDLE))
        self.feed(det(False), 1000)
        t_end = self.t
        self.feed(det(True), 3)
        self.assertAlmostEqual(self.timer.laps()[0].time, t_end)

    def test_rec_start_can_be_voided(self):
        """잘못 시작한 출발은 x(마지막 통과 무효)로 지운다. 그러면 실제 첫 통과부터 잰다."""
        self.start_session_timer()
        self.feed(det(False), 5)
        self.assertTrue(self.timer.void_last().rec_start)
        self.assertEqual(self.timer.valid_crossings(), [])

    def test_voided_rec_start_next_lap_counts(self):
        """기록 시작을 무효로 하면 다음 랩은 정지 출발로 치지 않아 최고 랩에 들고, 비고로 남는다."""
        self.start_session_timer()
        self.feed(det(False), 5)
        self.timer.void_last()
        self.feed(det(False), 200)                 # 잠금이 끝나고 다시 ARMED
        self.feed(det(True), 3)                    # 실제 첫 통과
        self.feed(det(False), 1000)
        self.feed(det(True), 3)
        laps = self.timer.laps()
        self.assertEqual(len(laps), 1)
        self.assertTrue(laps[0].counted)
        self.assertIn("기록 시작 무효", laps[0].note)
        self.assertAlmostEqual(self.timer.best_lap().time, laps[0].time)

    def test_voided_ordinary_crossing_keeps_first_lap_rule(self):
        """기록 시작이 아닌 통과를 무효로 했을 때는 첫 랩을 그대로 최고 랩에서 뺀다."""
        for _ in range(2):
            self.feed(det(False), 200)
            self.feed(det(True), 3)
        self.timer.crossings[0].void = True        # 사람이 먼저 선을 밟은 경우
        self.feed(det(False), 200)
        self.feed(det(True), 3)
        laps = self.timer.laps()
        self.assertEqual(len(laps), 1)
        self.assertFalse(laps[0].counted)

    def test_partial_line_does_not_arm(self):
        self.feed(det(False, intact=False, ratio=0.03), 10)
        self.assertEqual(self.timer.state, State.IDLE)

    def test_short_flicker_rejected_and_time_is_first_frame(self):
        self.feed(det(False), 3)
        evs = self.feed(det(True), 1) + self.feed(det(False), 1)   # 1프레임 깜빡임
        self.assertEqual([e.kind for e in evs], ["rejected"])
        evs = self.feed(det(True), 2) + self.feed(det(False), 1)   # 2프레임도 무시(confirm_frames=3)
        self.assertEqual([e.kind for e in evs], ["rejected"])
        self.assertEqual(self.timer.crossings, [])
        t_first = self.t
        evs = self.feed(det(True), 3)                              # 3프레임 이어지면 통과, 시각은 첫 프레임
        self.assertEqual([e.kind for e in evs], ["crossing"])
        self.assertAlmostEqual(self.timer.crossings[0].t, t_first)

    def test_laps_first_lap_excluded_and_void(self):
        for gap in (0, 12.0, 10.5, 10.2):
            self.feed(det(False), int(gap / 0.01) or 3)
            self.feed(det(True), 3)
        laps = self.timer.laps()
        self.assertEqual(len(laps), 3)
        self.assertFalse(laps[0].counted)
        self.assertAlmostEqual(self.timer.best_lap().time, 10.2, places=1)
        self.timer.void_last()
        self.assertEqual(len(self.timer.laps()), 2)
        self.assertAlmostEqual(self.timer.best_lap().time, 10.5, places=1)

    def test_long_occlusion_warning(self):
        self.feed(det(False), 3)
        evs = self.feed(det(True), 80)
        kinds = [e.kind for e in evs]
        self.assertEqual(kinds.count("long_occlusion"), 1)
        evs = self.feed(det(False), 1)
        self.assertEqual([e.kind for e in evs], ["occlusion_end"])


class QualifyingClockTest(unittest.TestCase):
    """예선 타이머: 카운트다운, 실수를 막는 중지 확인, 시간 종료 후에 끝난 랩 표시."""

    def test_start_countdown_and_time_up(self):
        q = QualifyingClock(360)
        self.assertEqual((q.state(100), q.remaining(100)), ("ready", 360))
        self.assertEqual(q.press(100.0), "start")
        self.assertEqual(q.state(130), "running")
        self.assertAlmostEqual(q.remaining(130), 330)
        self.assertFalse(q.poll_end(459.9))
        self.assertTrue(q.poll_end(460.0))          # 6분 뒤 한 번만
        self.assertFalse(q.poll_end(461.0))
        self.assertEqual((q.state(461), q.remaining(461)), ("finished", 0))
        self.assertEqual(q.press(462), "reset")
        self.assertEqual(q.state(462), "ready")

    def test_stop_needs_confirmation(self):
        q = QualifyingClock(360)
        q.press(0)
        self.assertEqual(q.press(10), "confirm")   # 실수로 한 번 눌러도 멈추지 않음
        self.assertTrue(q.confirming(11))
        self.assertEqual(q.state(11), "running")
        self.assertFalse(q.confirming(13.5))       # 3초 지나면 확인 대기 해제
        self.assertEqual(q.press(14), "confirm")
        self.assertEqual(q.press(15), "stop")      # 3초 안에 다시 누르면 중지·초기화
        self.assertEqual(q.state(16), "ready")

    def test_laps_after_time_up_are_marked(self):
        timer = LapTimer(DecisionConfig(arm_frames=1, confirm_frames=1), TimingConfig(lockout_s=0.5))
        t = 0.0
        for _ in range(5):                          # 10초 간격 통과 → 랩 4개 (t=10,20,30,40에 끝남)
            timer.update(0, t, det(False), 0)
            timer.update(0, t + 0.01, det(True), 0)
            t += 10.0
        timer.time_up_t = 25.0
        self.assertEqual([lap.after_time_up for lap in timer.laps()], [False, False, True, True])
        timer.time_up_t = None
        self.assertFalse(any(lap.after_time_up for lap in timer.laps()))


class LapPanelScrollTest(unittest.TestCase):
    """계측 화면 부품: 랩 목록 스크롤, REC 버튼, 휠 값, 관람용 화면에서 빠지는 운영 요소."""

    def test_scroll_is_clamped_to_list(self):
        from laptimer import ui
        timer = LapTimer(DecisionConfig(arm_frames=1, confirm_frames=1), TimingConfig(lockout_s=0.5))
        t = 0.0
        for _ in range(41):                       # 통과 41회 = 랩 40개
            timer.update(0, t, det(False), 0)
            timer.update(0, t + 0.01, det(True), 0)
            t += 10.0
        self.assertEqual(len(timer.laps()), 40)
        _, s, _ = ui.lap_panel(timer, 700, 380, t, [], scroll=0)
        self.assertEqual(s, 0)
        _, s, _ = ui.lap_panel(timer, 700, 380, t, [], scroll=10)
        self.assertEqual(s, 10)
        _, s, _ = ui.lap_panel(timer, 700, 380, t, [], scroll=999)   # 끝을 넘기면 가장 오래된 랩까지만
        fit = 40 - s
        self.assertGreater(fit, 5)
        self.assertLess(s, 40)
        _, s, _ = ui.lap_panel(timer, 2000, 380, t, [], scroll=5)    # 전부 들어가면 스크롤 없음
        self.assertEqual(s, 0)
        # REC 버튼: 계측 창에만 있고, 상태에 따라 색이 바뀐다. 관람용에는 없다
        for rec, (_, fill) in ui.REC_BUTTON.items():
            p, _, rect = ui.lap_panel(timer, 700, 380, t, [], rec=rec)
            x0, y0, x1, y1 = rect
            self.assertTrue(0 < x0 < x1 < 380 and 30 < y0 < y1 < 120)
            self.assertTrue((p[y0 + 3, x0 + 3:x0 + 10] == fill).all())
            _, _, rect = ui.lap_panel(timer, 700, 380, t, [], rec=rec, with_button=False)
            self.assertIsNone(rect)

    def test_wheel_delta_from_flags(self):
        from laptimer import ui
        for delta in (120, -120, 240, -360):
            flags = (delta << 16) | 0x0008                          # 하위 비트는 Ctrl 등 수정키
            self.assertEqual(ui.wheel_delta(flags), delta)
            self.assertEqual(ui.wheel_delta(flags & 0xFFFFFFFF), delta)  # 부호 없는 32비트로 와도

    def test_public_screen_has_no_operator_parts(self):
        """관람용(큰 화면) 하단: 키 안내 줄과 START 버튼 없이 시간 두 칸만."""
        from laptimer import ui
        q = ("ready", 360.0, False)
        bar, rect = ui.bottom_area(900, 200, 0.0, ("keys help", "keys"), q)
        self.assertIsNotNone(rect, "계측 창에는 버튼")
        x0, y0, x1, y1 = rect
        self.assertTrue(450 < x0 < x1 <= 900 and ui.KEYS_LINE_H <= y0 < y1 <= 200)
        pub, rect = ui.bottom_area(900, 200, 0.0, None, q, with_button=False)
        self.assertIsNone(rect, "관람용에는 버튼 없음")
        self.assertEqual(pub.shape, (200, 900, 3))
        self.assertFalse((pub[:ui.KEYS_LINE_H, 4:440] == bar[:ui.KEYS_LINE_H, 4:440]).all(), "키 안내 줄 없음")
        # 버튼 자리(초록)가 관람용에는 없다
        self.assertFalse((pub[y0 + 4:y1 - 4, x0 + 4:x1 - 4] == ui.QUAL_BUTTON["ready"][1]).all(axis=2).any())


class StateBarTest(unittest.TestCase):
    """영상 아래 상태 줄: 알약 글자, 관람용에서 빠지는 값, 폭에 맞는 크기."""

    def test_badge_follows_timer(self):
        from laptimer import ui
        timer = LapTimer(DecisionConfig(arm_frames=1, confirm_frames=3), TimingConfig(lockout_s=3.0))
        self.assertEqual(ui.state_badge(timer, 0.0)[0], "IDLE")
        self.assertEqual(ui.state_badge(timer, 0.0, "standby")[0], "STANDBY")
        timer.update(0, 0.0, det(False), 0)
        self.assertEqual(ui.state_badge(timer, 0.0)[0], "ARMED")
        timer.update(1, 0.1, det(True), 0)
        self.assertEqual(ui.state_badge(timer, 0.1)[0], "CONFIRM 1/3")
        timer.update(2, 0.2, det(True), 0)
        self.assertEqual(ui.state_badge(timer, 0.2)[0], "CONFIRM 2/3")
        timer.update(3, 0.3, det(True), 0)                 # 확정. 잠금은 첫 프레임(0.1)부터 잰다
        self.assertEqual(ui.state_badge(timer, 0.3)[0], "LOCKOUT 2.8s")
        self.assertEqual(ui.state_badge(timer, 99.0)[0], "LOCKOUT 0.0s")
        timer.update(4, 99.0, det(False), 0)
        self.assertEqual(timer.confirm_count(), 0)
        self.assertEqual(timer.lockout_left(99.0), 0.0)

    def test_bar_size_and_public_hides_counts(self):
        from laptimer import ui
        timer = laps_timer([5, 10.0], True)
        d = det(True)
        for width in (300, 640, 1276, 2400):                # 좁은 창에서도 예외 없이 그린다
            bar = ui.state_bar(width, timer, d, 18.5, "recording")
            self.assertEqual(bar.shape, (ui.state_bar_height(width), width, 3))
        full = ui.state_bar(1276, timer, d, 18.5, "recording")
        pub = ui.state_bar(1276, timer, d, 18.5, "recording", public=True)
        self.assertFalse((full == pub).all(), "관람용에는 hidden·run이 없다")
        # 대기 중에는 지금 달리는 랩을 보여 주지 않는다(오른쪽이 비어 있음)
        standby = ui.state_bar(1276, timer, d, 18.5, "standby")
        self.assertTrue((standby[:, 900:] == ui.BAR_BG).all())

    def test_flash_text(self):
        import lap_timer
        from laptimer.timing import Event
        timer = laps_timer([5, 12.5], True)
        c = timer.crossings[-1]
        self.assertEqual(lap_timer.crossing_flash(timer, Event("crossing", c.t, 0, "", c))[0], "CROSSING  lap 2  12.500 s")
        c0 = timer.crossings[0]
        self.assertEqual(lap_timer.crossing_flash(timer, Event("crossing", c0.t, 0, "", c0))[0], "LAP 1 START")


class RenderTest(unittest.TestCase):
    """계측 창 전체: 어떤 창 크기에서도 그 크기에 꼭 맞고, 버튼 사각형이 그려진 자리를 가리킨다."""

    def setUp(self):
        from laptimer.camera import Frame
        self.layout = build_layout(LineConfig(mode="polyline", points=[[110.0, 206.0], [530.0, 195.0]], num_samples=64),
                                   (synth.W, synth.H))
        self.frame = Frame(0, 18.5, None, 0.0, synth.background(), wall=1e9)
        self.det = Detection(np.ones(64, bool), np.ones(64, bool), np.zeros(64), 0.0, 0, -1, False, True)

    def draw(self, size, **kw):
        import lap_timer
        return lap_timer.render(self.frame, self.layout, self.det, laps_timer([5, 10.0], True), [("INFO", (150, 150, 150))],
                                [("ALERT", (40, 40, 210))], size, 0, ("ready", 360.0, False), "recording", **kw)

    def test_fits_window_and_buttons_are_where_drawn(self):
        from laptimer import ui
        for size in ((1660, 874), (1180, 640), (1920, 1080), (1000, 500)):
            with self.subTest(size=size):
                canvas, _, qual, rec, _ = self.draw(size)
                self.assertEqual(canvas.shape, (size[1], size[0], 3))
                self.assertTrue((canvas[(qual[1] + qual[3]) // 2, qual[0] + 3] == ui.QUAL_BUTTON["ready"][1]).all())
                self.assertTrue((canvas[(rec[1] + rec[3]) // 2, rec[0] + 3] == ui.REC_BUTTON["recording"][1]).all())

    def test_public_has_no_buttons(self):
        canvas, _, qual, rec, _ = self.draw((1600, 720), public=True)
        self.assertEqual(canvas.shape, (720, 1600, 3))
        self.assertIsNone(qual)
        self.assertIsNone(rec)


def laps_timer(gaps: list[float], start_lap: bool = False) -> LapTimer:
    """gaps(초) 간격으로 통과시킨 타이머. start_lap이면 t=0이 기록 시작(첫 랩 출발)."""
    timer = LapTimer(DecisionConfig(arm_frames=1, confirm_frames=1), TimingConfig(lockout_s=0.5), start_lap)
    t = 0.0
    timer.update(0, t, det(False), 0)
    for g in gaps:
        t += g
        timer.update(0, t - 0.01, det(False), 0)
        timer.update(0, t, det(True), 0)
    return timer


def thin_tape(seed: int = 0, dx: int = 0, dy: int = 0, car: bool = False) -> np.ndarray:
    """폭 3 px의 가는 테이프. 카메라가 밀리면 바닥 무늬까지 장면 전체가 (dx, dy)만큼 옮겨 보인다.
    seed는 프레임마다 다른 센서 잡음, car면 차량이 선 위."""
    m = 40
    floor = np.random.default_rng(0).normal(0, 6, (synth.H + 2 * m, synth.W + 2 * m, 3))
    noise = np.random.default_rng(seed + 1).normal(0, 2, (synth.H, synth.W, 3))
    img = np.clip(110 + floor[m - dy:m - dy + synth.H, m - dx:m - dx + synth.W] + noise, 0, 255).astype(np.uint8)
    cv2.line(img, (100 + dx, 207 + dy), (540 + dx, 195 + dy), (40, 40, 200), 3, cv2.LINE_AA)
    if car:
        cv2.rectangle(img, (300 + dx, 185 + dy), (340 + dx, 215 + dy), (30, 30, 30), -1)
    return img


def tape_config() -> Config:
    """thin_tape()의 테이프 중심을 따라 찍은 polyline 보정. 색 범위는 테이프 색에서 자동."""
    cfg = Config()
    cfg.line.mode = "polyline"
    cfg.line.points = [[110.0, 206.73], [320.0, 201.0], [530.0, 195.27]]   # 중심 y = 207 - 12(x-100)/440
    lay = build_layout(cfg.line, (synth.W, synth.H))
    bg = thin_tape()
    hsv = bgr_to_hsv(LineDetector(lay, ColorConfig(), DiffConfig(), DecisionConfig(), bg).core_color(bg))
    for k, v in auto_color_range(hsv).items():
        setattr(cfg.color, k, v)
    cfg.diff.threshold = 40
    return cfg


class FindTapeTest(unittest.TestCase):
    """대충 그은 선 근처에서 가는 테이프 찾기(geometry.find_tape)."""

    @staticmethod
    def scene() -> np.ndarray:
        img = thin_tape()
        cv2.rectangle(img, (548, 150), (640, 240), (70, 70, 70), -1)       # 오른쪽 끝 너머 덕트(어두운 덩어리)
        cv2.line(img, (300, 186), (310, 180), (30, 30, 30), 2)             # 선 위쪽 바닥의 짧은 화살표 표시
        cv2.line(img, (310, 180), (320, 186), (30, 30, 30), 2)
        return img

    def assert_on_tape(self, pts, delta=0.5):
        for x, y in pts:
            self.assertAlmostEqual(y, 207 - 12 * (x - 100) / 440, delta=delta)

    def test_rough_and_tilted_lines(self):
        from laptimer.geometry import find_tape
        img = self.scene()
        for a, b in (((115, 222), (525, 210)),          # 15 px 아래로
                     ((115, 186), (525, 175)),          # 20 px 위로(화살표 쪽)
                     ((115, 222), (525, 180))):         # 비스듬히(+15 / -15)
            pts = find_tape(img, a, b)
            self.assert_on_tape(pts)
            self.assertAlmostEqual(pts[0][0], 115, delta=12)
            self.assertAlmostEqual(pts[-1][0], 525, delta=12)

    def test_long_line_is_trimmed_to_tape(self):
        from laptimer.geometry import find_tape
        pts = find_tape(self.scene(), (60, 215), (620, 200))       # 테이프 밖(왼쪽 바닥, 오른쪽 덕트)까지 길게
        self.assert_on_tape(pts)
        self.assertTrue(95 <= pts[0][0] <= 125, pts)
        self.assertTrue(520 <= pts[-1][0] <= 545, pts)               # 덕트(548~) 앞에서 끝남

    def test_no_tape_nearby(self):
        from laptimer.geometry import find_tape
        with self.assertRaises(ValueError):
            find_tape(self.scene(), (115, 280), (525, 270))          # 테이프에서 70 px 떨어진 바닥

    def test_calibrate_rough_clicks(self):
        """보정 화면: 양 끝을 대충 찍어도 테이프에 맞춘 세 점이 된다."""
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        import calibrate
        cfg, pts = tape_config(), []
        img = self.scene()
        for x, y in ((112, 219), (528, 183)):
            calibrate.add_point(cfg, pts, x, y)
            note = calibrate.finish_point(cfg, pts, img, True)
        self.assertEqual(len(pts), 3)
        self.assertTrue(note.startswith("line fitted"))
        self.assert_on_tape(pts)


class CalibrateScreenTest(unittest.TestCase):
    """보정 창 그리기(calibrate.show)."""

    def test_strip_width_matches_view_at_any_scale(self):
        """띠 뷰 폭 int(폭 * scale)과 줄인 화면 폭이 어느 배율에서나 같아 이어 붙일 수 있다."""
        from unittest import mock
        import calibrate
        img = np.zeros((720, 1280, 3), np.uint8)
        with mock.patch.object(calibrate.cv2, "imshow"):
            for scale in (0.5, 0.67, 0.82, 0.93, 1.0):
                strip = np.zeros((14, int(img.shape[1] * scale), 3), np.uint8)
                self.assertEqual(calibrate.show(img, scale, [], strip).shape[1], strip.shape[1])


class RealignTest(unittest.TestCase):
    """계측 중 선 다시 맞추기(r·e). 충돌로 카메라가 5~14 px 밀린 경우."""

    def test_follows_camera_shift(self):
        from laptimer.realign import realign
        cfg, bg = tape_config(), thin_tape()
        frames = [thin_tape(s, 7, -5) for s in range(5)]
        old = LineDetector(build_layout(cfg.line, (synth.W, synth.H)), cfg.color, cfg.diff, cfg.decision, bg)
        self.assertTrue(old.process(frames[0]).occluded)          # 밀린 채로는 선이 계속 '가려짐'
        a = realign(cfg, cfg.line.points, bg, frames)
        self.assertTrue(a.moved)
        self.assertAlmostEqual(a.dx, 7, delta=0.3)
        self.assertAlmostEqual(a.dy, -5, delta=0.3)
        for p, q in zip(cfg.line.points, a.points):              # 옮긴 뒤 테이프 중심에 다시 맞춤
            self.assertAlmostEqual(q[0], p[0] + 7, delta=1.0)
            self.assertAlmostEqual(q[1], p[1] - 5, delta=0.6)
        new = LineDetector(a.layout, cfg.color, cfg.diff, cfg.decision, a.reference)
        self.assertTrue(new.process(thin_tape(9, 7, -5)).intact)
        self.assertTrue(new.process(thin_tape(9, 7, -5, car=True)).occluded)   # 새 위치에서도 차를 잡는다

    def test_not_moved_only_new_reference(self):
        from laptimer.realign import realign
        cfg, bg = tape_config(), thin_tape()
        a = realign(cfg, cfg.line.points, bg, [thin_tape(s) for s in range(5)])
        self.assertFalse(a.moved)
        self.assertEqual(a.points, cfg.line.points)

    def test_manual_points_snap_to_tape(self):
        from laptimer.realign import realign
        cfg, bg = tape_config(), thin_tape()
        frames = [thin_tape(s, 30, 10) for s in range(3)]               # 자동으로 재기엔 많이 밀림 → 손으로
        rough = [[p[0] + 30 + 2, p[1] + 10 + 2] for p in cfg.line.points]   # 2 px쯤 어긋나게 놓아도
        a = realign(cfg, cfg.line.points, bg, frames, manual=rough)
        for p, q in zip(cfg.line.points, a.points):
            self.assertAlmostEqual(q[1] - (q[0] - p[0] - 30) * (-12 / 440), p[1] + 10, delta=0.8)   # 중심으로

    def test_manual_rough_points_find_tape(self):
        """e로 옮길 때도 테이프 근처(15 px쯤)에 대충 놓으면 테이프를 찾아 맞춘다."""
        from laptimer.realign import realign
        cfg, bg = tape_config(), thin_tape()
        frames = [thin_tape(s, 30, 10) for s in range(3)]
        rough = [[p[0] + 30, p[1] + 10 + 15] for p in cfg.line.points]
        a = realign(cfg, cfg.line.points, bg, frames, manual=rough)
        for x, y in a.points:
            self.assertAlmostEqual(y, 207 + 10 - 12 * (x - 30 - 100) / 440, delta=0.6)

    def test_manual_falls_back_when_found_line_leaves_image(self):
        """찾은 선이 화면 밖으로 나가면 실패하지 않고 놓은 자리에서 붙이는 대안을 쓴다."""
        from unittest import mock
        from laptimer.realign import realign
        cfg, bg = tape_config(), thin_tape()
        outside = [[-5.0, 209.0], [320.0, 201.0], [530.0, 195.27]]
        with mock.patch("laptimer.realign.find_tape", return_value=outside):
            a = realign(cfg, cfg.line.points, bg, [bg] * 3, manual=cfg.line.points)
        for p, q in zip(cfg.line.points, a.points):
            self.assertAlmostEqual(q[1], p[1], delta=1.0)

    def test_manual_off_image_uses_found_line(self):
        """놓은 끝점이 화면 밖이어도 찾은 선이 있으면 그것을 쓴다."""
        from laptimer.realign import realign
        cfg, bg = tape_config(), thin_tape()
        rough = [[-3.0, 209.0], [320.0, 201.0], [530.0, 195.27]]
        a = realign(cfg, cfg.line.points, bg, [bg] * 3, manual=rough)
        for x, y in a.points:
            self.assertGreaterEqual(x, 0)
            self.assertAlmostEqual(y, 207 - 12 * (x - 100) / 440, delta=0.6)

    def test_refuses_when_points_off_tape(self):
        from laptimer.realign import AlignError, realign
        cfg, bg = tape_config(), thin_tape()
        far = [[p[0], p[1] + 40] for p in cfg.line.points]           # 바닥 위에 놓은 점
        with self.assertRaises(AlignError) as cm:
            realign(cfg, cfg.line.points, bg, [bg] * 3, manual=far)
        self.assertIn("테이프 위가 아닙니다", str(cm.exception))
        self.assertIn("off the tape", cm.exception.en)

    def test_dark_tape_contrast_check(self):
        """검은 테이프는 색 범위가 '어두우면 테이프'라 회색 바닥도 통과한다 → 대비로 걸러야 한다."""
        from laptimer.realign import AlignError, realign
        cfg, bg = tape_config(), thin_tape()
        cfg.color.h_lo, cfg.color.h_hi, cfg.color.s_lo, cfg.color.s_hi, cfg.color.v_lo, cfg.color.v_hi = \
            0, 179, 0, 255, 0, 200                                    # 바닥(밝기 ~110)도 '테이프 색'
        with self.assertRaises(AlignError):   # 테이프 찾기 범위(±25 px) 밖에 놓은 점
            realign(cfg, cfg.line.points, bg, [bg] * 3, manual=[[p[0], p[1] - 40] for p in cfg.line.points])

    def test_camera_still_moving(self):
        from laptimer.realign import AlignError, realign
        cfg, bg = tape_config(), thin_tape()
        frames = [thin_tape(s, s, 0) for s in range(10)]              # 모으는 동안 1 px씩 계속 밀림
        with self.assertRaises(AlignError) as cm:
            realign(cfg, cfg.line.points, bg, frames)
        self.assertIn("still moving", cm.exception.en)

    def test_timer_rearm_after_realign(self):
        timer = LapTimer(DecisionConfig(arm_frames=3), TimingConfig(lockout_s=1.0))
        for i in range(3):
            timer.update(i, i * 0.01, det(False), 0)
        self.assertEqual(timer.state, State.ARMED)
        timer.rearm()
        self.assertEqual(timer.state, State.IDLE)
        timer.update(3, 0.03, det(True), 0)                       # 바꿔 끼운 직후의 가림은 통과가 아님
        self.assertEqual(timer.crossings, [])

    def test_auto_diff_threshold_is_capped(self):
        from laptimer.detector import DIFF_THRESHOLD_MAX, auto_diff_threshold
        quiet = np.full(1000, 10.0)
        self.assertAlmostEqual(auto_diff_threshold(quiet), 30.0)
        noisy = np.concatenate([quiet, np.full(20, 76.0)])           # 보정 중 사람이 선 옆에서 움직인 경우 → 228
        self.assertEqual(auto_diff_threshold(noisy), DIFF_THRESHOLD_MAX)


class TeamAndWebTest(unittest.TestCase):
    """팀 이름과 중계 웹: 폴더 이름 변환, /state 내용, 서버 응답, 패널 제목."""

    def test_safe_name_for_folder(self):
        from laptimer.recorder import safe_name
        self.assertEqual(safe_name("  로켓팀   R-1  "), "로켓팀 R-1")
        self.assertEqual(safe_name('A/B:C*D?"E<F>|G\\H'), "A_B_C_D__E_F__G_H")
        self.assertEqual(safe_name("팀."), "팀")
        self.assertEqual(len(safe_name("가" * 100)), 40)

    def test_run_state_running_lap(self):
        from laptimer.web import run_state
        timer = laps_timer([5, 10.0], True)          # 출발 t=0, 통과 t=5, t=15
        s = run_state(timer, 18.5)
        self.assertEqual((s["lap_no"], s["lap_running"]), (3, 3.5))
        self.assertEqual((s["last"]["text"], s["best"]["text"]), ("10.000", "10.000"))
        self.assertEqual([lap["mark"] for lap in s["laps"]], ["S 정지 출발(제외)", "★ 최고"])
        self.assertEqual(s["laps"][0]["diff"], "-5.000")

    def test_server_serves_page_and_state(self):
        import json
        import urllib.request
        from laptimer.web import LiveServer
        srv = LiveServer(0, host="127.0.0.1")   # 시험은 이 PC 안에서만(방화벽 창이 뜨지 않게)
        try:
            base = f"http://127.0.0.1:{srv.port}"
            page = urllib.request.urlopen(base + "/", timeout=5).read().decode("utf-8")
            self.assertIn("현재 랩", page)
            self.assertNotIn("팀 순위", page)                         # 지금 경기만 보여 준다
            srv.publish({"team": "로켓팀", "run": None})
            with urllib.request.urlopen(base + "/state", timeout=5) as r:
                self.assertEqual(r.headers["Cache-Control"], "no-store")
                self.assertEqual(json.loads(r.read().decode("utf-8"))["team"], "로켓팀")
            with self.assertRaises(urllib.error.HTTPError) as cm:
                urllib.request.urlopen(base + "/config.json", timeout=5)   # 페이지와 상태 말고는 내주지 않음
            cm.exception.close()
            # 쓰고 있는 포트를 주면 다음 번호로 연다
            srv2 = LiveServer(srv.port, host="127.0.0.1")
            self.assertNotEqual(srv2.port, srv.port)
            srv2.close()
        finally:
            srv.close()

    def test_team_name_in_panel_title(self):
        from laptimer import ui
        timer = laps_timer([5, 10.0], True)
        plain, _, _ = ui.lap_panel(timer, 700, 380, 20.0, [])
        named, _, _ = ui.lap_panel(timer, 700, 380, 20.0, [], team=("TEAM  로켓팀 아주 긴 팀 이름" * 3, ui.YELLOW))
        self.assertFalse((plain[:45] == named[:45]).all())
        self.assertTrue((plain[60:] == named[60:]).all())       # 제목 줄만 바뀌고, 긴 이름도 패널을 넘지 않음
        self.assertTrue((named[:45, 370:] == ui.PANEL_BG).all())


class ErrorModelTest(unittest.TestCase):
    """시차 오차 계산식을 손으로 계산한 값과 견준다."""

    def test_example_table(self):
        """예시 두 경우: 1.8 ms, 16.7 ms."""
        d = occlusion_offset(2.0, 1.0, 0.2)
        self.assertAlmostEqual(d, 0.10)
        self.assertAlmostEqual(abs(lap_time_error(d, 5.0, 5.5)) * 1000, 1.8, places=1)
        d = occlusion_offset(1.5, 1.5, 0.2)
        self.assertAlmostEqual(d, 0.20)
        self.assertAlmostEqual(abs(lap_time_error(d, 4.0, 6.0)) * 1000, 16.7, places=1)


class CameraChoiceTest(unittest.TestCase):
    """Brio가 아닌 카메라: 설정의 카메라를 도구의 기본값으로 쓰고, 런처 칸의 값을 도구에 넘긴다."""

    def test_probe_uses_configured_camera(self):
        import tempfile
        from unittest import mock
        import probe_camera
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(probe_camera, "app_dir", return_value=Path(tmp)):
                self.assertEqual(probe_camera.configured_device(), "BRIO")   # 설정이 없으면 기본값
                c = Config()
                c.camera.device = "C920"
                c.save(Path(tmp) / "config.json")
                self.assertEqual(probe_camera.configured_device(), "C920")

    def test_launcher_passes_camera_to_tools(self):
        from types import SimpleNamespace
        from unittest import mock
        try:
            from laptimer.launcher import MODES, Launcher
        except ImportError:                                  # tkinter 없는 Python
            self.skipTest("tkinter 없음")
        fake = SimpleNamespace(start=mock.Mock(), _camera=lambda: "C920", _duration=lambda: None,
                               mode_var=SimpleNamespace(get=lambda: next(iter(MODES))))
        Launcher.probe(fake)
        self.assertEqual(fake.start.call_args.args[1][:2], ["--device", "C920"])
        Launcher.calibrate(fake)
        self.assertEqual(fake.start.call_args.args[1][-2:], ["--camera", "C920"])
        Launcher.record(fake)
        self.assertEqual(fake.start.call_args.args[1][:2], ["--camera", "C920"])
        # 비어 있으면 기본값
        self.assertEqual(Launcher._camera(SimpleNamespace(camera_var=SimpleNamespace(get=lambda: "  "))), "BRIO")


class ConfigTest(unittest.TestCase):
    """설정 저장·읽기 왕복: 모르는 키가 있어도 읽히고, None 값(자동 노출 등)이 유지된다."""

    def test_roundtrip_and_unknown_keys(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.json"
            c = Config()
            c.line.points = [[1.5, 2.0], [3, 4]]
            c.camera.device = "1"
            c.save(p)
            data = json.loads(p.read_text(encoding="utf-8"))
            data["unknown"] = 1
            data["camera"]["exposure"] = None
            p.write_text(json.dumps(data), encoding="utf-8")
            c2 = Config.load(p)
            self.assertEqual(c2.line.points, [[1.5, 2.0], [3, 4]])
            self.assertIsNone(c2.camera.exposure)
            self.assertEqual(c2.reference_path(p), Path(tmp).resolve() / "reference.png")


if __name__ == "__main__":
    unittest.main()

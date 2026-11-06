"""합성 영상을 녹화 파일로 만들어 lap_timer 재생 모드 전체 경로를 시험한다."""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import laptimer  # noqa: F401,E402
import cv2  # noqa: E402

import lap_timer  # noqa: E402
import synth  # noqa: E402
from laptimer.camera import FileSource  # noqa: E402
from laptimer.config import Config  # noqa: E402

FPS = 60.0
PERIOD = 4.0          # 랩타임(합성)
SPEED = 400.0         # px/s
LAPS = 3


T0 = 1000.0


def make_replay(tmp: Path, hold_s: float = 0.0) -> tuple[Config, Path]:
    """합성 녹화(video.avi, frames.csv)와 보정 설정을 tmp에 만든다.
    hold_s초 동안은 차량이 선 위에 서 있다가 사라진다(선에 붙여 놓고 기록을 시작한 경우)."""
    bg = synth.background()
    # 프레임 타임스탬프에 일정한 오프셋과 프레임 하나 드롭을 넣어 frames.csv 경로까지 시험
    n = int((LAPS + 1) * PERIOD * FPS)
    vw = cv2.VideoWriter(str(tmp / "video.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (synth.W, synth.H))
    with open(tmp / "frames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame_idx", "rec_idx", "t_s"])
        rec = 0
        for i in range(n):
            if i == 100:
                continue  # 드롭
            t = i / FPS
            # 선 위에 세워 둔 차량: 앞면이 선을 15px 넘어간 위치
            vw.write(synth.frame_at(bg, PERIOD / 2 + 15 / SPEED if t < hold_s else t, PERIOD, SPEED, noise_seed=i))
            w.writerow([i, rec, f"{T0 + t:.6f}"])
            rec += 1
    vw.release()

    cfg = Config()
    cfg.line.points = [list(p) for p in synth.TAPE]
    cfg.timing.lockout_s = 1.0
    cfg.diff.threshold = 45
    cfg.color.h_lo, cfg.color.h_hi, cfg.color.s_lo, cfg.color.v_lo = 170, 10, 80, 80
    cfg_path = tmp / "config.json"
    cfg.save(cfg_path)
    cv2.imwrite(str(tmp / "reference.png"), bg)
    return cfg, cfg_path


class PipelineTest(unittest.TestCase):
    """합성 녹화를 lap_timer에 통째로 넣어 세션 폴더의 결과 파일까지 확인한다."""

    def test_standby_saves_nothing(self):
        """기록 시작(REC START)을 누르지 않으면 세션 폴더도 기록도 만들지 않는다."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg, cfg_path = make_replay(tmp)
            out = lap_timer.run(cfg, cfg_path, FileSource(tmp / "video.avi", tmp / "frames.csv"), display=False,
                                record=False, out_root=tmp / "out", auto_start=False)
            self.assertIsNone(out)
            self.assertFalse((tmp / "out").exists() and any((tmp / "out").iterdir()))

    def test_replay_detects_every_lap(self):
        """기록 시작(첫 프레임)이 통과 #1(첫 랩 출발)이고, 그 뒤 매 주기 통과가 하나씩 잡힌다.
        차량을 선 위에 세워 두고 시작해도(hold_s) 결과가 같다."""
        for hold_s in (0.0, 1.0):
            with self.subTest(hold_s=hold_s), tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                cfg, cfg_path = make_replay(tmp, hold_s)
                source = FileSource(tmp / "video.avi", tmp / "frames.csv")
                out = lap_timer.run(cfg, cfg_path, source, display=False, record=False, out_root=tmp / "out",
                                    session_name="s")
                with open(out / "crossings.csv", encoding="utf-8") as f:
                    crossings = list(csv.DictReader(f))
                with open(out / "laps.csv", encoding="utf-8") as f:
                    laps = list(csv.DictReader(f))
                with open(out / "frames.csv", encoding="utf-8") as f:
                    drops = sum(int(r["dropped"]) for r in csv.DictReader(f))

                # 출발 + 매 주기 통과 LAPS+1회(첫 통과는 t=PERIOD/2 부근)
                self.assertEqual([c["rec_start"] for c in crossings], ["1"] + ["0"] * (LAPS + 1))
                self.assertAlmostEqual(float(crossings[0]["t_s"]), T0)
                for k, c in enumerate(crossings[1:]):
                    # 차량 앞면이 테이프 아래 side 샘플(약 y=211.5, line_y=207보다 4.5px 앞)에 닿는 시각
                    expect = T0 + PERIOD / 2 + k * PERIOD - 4.5 / SPEED
                    self.assertAlmostEqual(float(c["t_s"]), expect, delta=1.5 / FPS)
                self.assertEqual(len(laps), LAPS + 1)
                self.assertAlmostEqual(float(laps[0]["lap_time_s"]), PERIOD / 2 - 4.5 / SPEED, delta=1.5 / FPS)
                self.assertEqual(laps[0]["counted"], "0")
                self.assertIn("기록 시작", laps[0]["note"])
                for lap in laps[1:]:
                    self.assertAlmostEqual(float(lap["lap_time_s"]), PERIOD, delta=1.01 / FPS)
                    self.assertEqual(lap["counted"], "1")
                # 최고 랩 표시가 정확히 한 줄(예전에는 laps()가 새 객체를 만들어 `is` 비교로 하나도 안 찍혔음)
                self.assertEqual(sum(lap["best"] == "1" for lap in laps), 1)
                self.assertEqual((out / "summary.txt").read_text(encoding="utf-8").count("  *"), 1)
                self.assertEqual(drops, 1)
                self.assertTrue((out / "crossing_002.jpg").exists())

    def test_replay_with_other_diff_threshold(self):
        """--diff-threshold로 녹화본을 다른 차분 임계값으로 다시 판정한다(카메라 없이). 원래 설정 파일은 그대로."""
        import json
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg, cfg_path = make_replay(tmp)
            argv = ["lap_timer.py", "--config", str(cfg_path), "--video", str(tmp / "video.avi"),
                    "--frames-csv", str(tmp / "frames.csv"), "--no-display", "--out", str(tmp / "out"),
                    "--duration", "6", "--diff-threshold", "33"]
            with mock.patch.object(sys, "argv", argv):
                lap_timer.main()
            (out,) = (tmp / "out").iterdir()
            self.assertEqual(json.loads((out / "config.json").read_text(encoding="utf-8"))["diff"]["threshold"], 33)
            self.assertEqual(json.loads(cfg_path.read_text(encoding="utf-8"))["diff"]["threshold"], 45)

    def test_session_folder_is_team_dash_time(self):
        """팀 이름을 주면 세션 폴더가 '팀이름-시각'이고 summary.txt에 원래 팀 이름이 남는다."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cfg, cfg_path = make_replay(tmp)
            out = lap_timer.run(cfg, cfg_path, FileSource(tmp / "video.avi", tmp / "frames.csv"), display=False,
                                record=False, out_root=tmp / "out", team="로켓팀 R/1", duration=7.0)
            self.assertRegex(out.name, r"^replay_로켓팀 R_1-\d{8}_\d{6}$")   # 재생이라 replay_ 앞머리
            summary = (out / "summary.txt").read_text(encoding="utf-8")
            self.assertIn("팀: 로켓팀 R/1", summary)
            self.assertIn("완주 랩: 2", summary)


if __name__ == "__main__":
    unittest.main()

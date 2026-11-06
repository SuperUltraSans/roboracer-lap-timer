"""세션 기록: 원본 영상, 프레임별 타임스탬프 로그, 통과·랩 기록, 통과 순간 스냅샷, 팀 이름.

세션 폴더 하나에 다음 파일이 생긴다.
  config.json, reference.png, camera.json   그 세션의 설정, 기준 영상, 카메라 정보
  video.avi                                 원본 영상. frames.csv와 함께 있으면 같은 시각으로 다시 판정할 수 있다
  frames.csv                                프레임별 타임스탬프와 판정 값
  events.log                                통과, 경고 등 사건 로그
  crossings.csv, laps.csv, summary.txt      통과와 랩 결과
  crossing_NNN.jpg                          통과 순간 스냅샷

디스크 쓰기가 느려도 계측이 밀리지 않도록, 영상과 이미지는 별도 스레드에서 쓴다.
"""
from __future__ import annotations

import csv
import json
import queue
import re
import shutil
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from .config import Config
from .detector import Detection
from .timing import Event, LapTimer, best_of, format_time, kst

# frames.csv 열. frame_idx 캡처 순번, rec_idx 영상 안 번호(-1이면 영상에 없음), t_s 계측 시각, cam_ms·host_s 원시 시각,
# dt_ms 직전 프레임과의 간격, dropped 간격으로 추정한 누락 수, masked 판정에서 뺀 샘플 수, wall 벽시계(epoch 초)
FRAME_FIELDS = ["frame_idx", "rec_idx", "t_s", "cam_ms", "host_s", "dt_ms", "dropped",
                "occluded_ratio", "max_run", "occluded", "state", "masked", "wall"]


def event_text(ev: Event) -> str:
    """이벤트를 로그 한 줄로 만든다."""
    return f"[{ev.kind}] frame={ev.frame_idx} t={ev.t:.6f}  {ev.message}"


def safe_name(team: str, limit: int = 40) -> str:
    """팀 이름을 폴더 이름에 쓸 수 있게 바꾼다(Windows 금지 문자 → _, 앞뒤 공백·끝의 점 제거, 길이 제한)."""
    s = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", " ".join(team.split()))
    return s[:limit].strip().rstrip(".")


def summary_text(timer: LapTimer, title: str, team: str = "") -> str:
    """summary.txt 내용(통과 수, 최고 랩, 랩 목록). 저장하지 않는 재생 판정의 결과 출력에도 쓴다."""
    laps = timer.laps()
    best = best_of(laps)
    lines = [title] + ([f"팀: {team}"] if team else []) + [
        f"유효 통과: {len(timer.valid_crossings())}회 (무효 {sum(c.void for c in timer.crossings)}회)",
        f"완주 랩: {len(laps)}",
        f"최고 랩: {format_time(best.time)} (랩 {best.n})" if best else "최고 랩: -"]
    if timer.time_up_t is not None:
        late = sum(lap.after_time_up for lap in laps)
        lines.append(f"예선 타이머 종료 시각 t={timer.time_up_t:.6f} — 종료 후에 끝난 랩 {late}개(T 표시)")
    lines.append("")
    lines += [f"랩 {lap.n:3d}  {format_time(lap.time):>10}  {'*' if best is lap else ' '}"
              f"{'T' if lap.after_time_up else ' '} {lap.note}" for lap in laps]
    return "\n".join(lines) + "\n"


class Session:
    """세션 폴더 하나의 기록을 맡는다. 판정은 하지 않고 계측 루프가 넘겨준 것을 저장한다."""

    def __init__(self, root: Path, config: Config, config_path: Path, camera_info: dict,
                 frame_size: tuple[int, int], fps: float, record_video: bool, name: str | None = None,
                 team: str = ""):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.dir = root / (name or stamp)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.team = team
        # 설정과 기준 영상을 함께 남겨, 보정을 다시 한 뒤에도 이 세션을 같은 조건으로 다시 판정할 수 있게 한다
        config.save(self.dir / "config.json")
        ref = config.reference_path(config_path)
        if ref.exists():
            shutil.copy2(ref, self.dir / "reference.png")
        with open(self.dir / "camera.json", "w", encoding="utf-8") as f:
            json.dump(camera_info, f, ensure_ascii=False, indent=2, default=str)

        self._frames_f = open(self.dir / "frames.csv", "w", newline="", encoding="utf-8")
        self._frames = csv.writer(self._frames_f)
        self._frames.writerow(FRAME_FIELDS)
        self._events_f = open(self.dir / "events.log", "a", encoding="utf-8")
        self.rec_count = 0
        self.rec_dropped = 0

        self._writer = None
        if record_video:
            # 여기 넘기는 fps는 영상 파일에 적히는 명목값이다. 실제 시각은 frames.csv에 있다
            self._writer = cv2.VideoWriter(str(self.dir / "video.avi"),
                                           cv2.VideoWriter_fourcc(*config.record.fourcc),
                                           max(fps, 1.0), frame_size)
            if not self._writer.isOpened():
                self.log(f"[경고] 녹화 파일을 열지 못했습니다 (fourcc={config.record.fourcc})")
                self._writer = None
            else:
                self._writer.set(cv2.VIDEOWRITER_PROP_QUALITY, config.record.quality)
        # 영상 인코딩·이미지 저장은 계측 루프를 막지 않도록 별도 스레드에서 처리한다
        self._jobs: queue.Queue = queue.Queue(maxsize=max(90, int(fps * 3)))  # 약 3초 분량
        self._thread = threading.Thread(target=self._work, name="recorder", daemon=True)
        self._thread.start()
        self.log(f"세션 시작: {self.dir}" + (f"  (팀: {team})" if team else "  (팀 이름 없음)"))

    # ------------------------------------------------------------ 영상·이미지

    def write_frame(self, img: np.ndarray) -> int:
        """녹화 큐에 넣고 영상 안의 프레임 번호를 돌려준다. 큐가 가득 차면 -1."""
        if self._writer is None:
            return -1
        # 기다리지 않는다. 영상에서 프레임이 빠지는 편이 계측 루프가 밀리는 것보다 낫다.
        # 큐에 넣은 것만 세므로 돌려주는 번호는 영상 안의 실제 위치와 일치한다
        try:
            self._jobs.put_nowait(("frame", img))
        except queue.Full:
            self.rec_dropped += 1
            return -1
        self.rec_count += 1
        return self.rec_count - 1

    def save_image(self, name: str, img: np.ndarray) -> None:
        """이미지 저장을 작업 스레드에 맡긴다. 1초 안에 큐에 자리가 나지 않으면 건너뛴다."""
        try:
            self._jobs.put(("image", self.dir / name, img), timeout=1.0)
        except queue.Full:
            self.log(f"[경고] 이미지 저장 대기열이 가득 차 {name} 저장을 건너뜀")

    def _work(self) -> None:
        """큐에 들어온 순서대로 영상 프레임과 이미지를 쓴다. None을 받으면 끝낸다."""
        while True:
            job = self._jobs.get()
            if job is None:
                break
            if job[0] == "frame":
                self._writer.write(job[1])
            else:
                cv2.imwrite(str(job[1]), job[2])

    # ------------------------------------------------------------ 로그

    def log_frame(self, frame, rec_idx: int, dt_ms: float | None, dropped: int,
                  det: Detection | None, state: str, wall: float | None = None) -> None:
        """frames.csv에 한 줄 쓴다. 판정 없이 녹화만 할 때는 det가 None이고 판정 열은 비운다."""
        self._frames.writerow([
            frame.idx, rec_idx, f"{frame.t:.6f}",
            "" if frame.cam_ms is None else f"{frame.cam_ms:.3f}", f"{frame.host:.6f}",
            "" if dt_ms is None else f"{dt_ms:.3f}", dropped,
            *(["", "", ""] if det is None else [f"{det.occluded_ratio:.4f}", det.max_run, int(det.occluded)]),
            state, "" if det is None or det.masked is None else int(det.masked.sum()),
            "" if wall is None else f"{wall:.3f}"])

    def log(self, message: str) -> None:
        """사건을 표준 출력과 events.log에 남긴다."""
        line = f"{datetime.now().isoformat(timespec='milliseconds')}  {message}"
        print(line, flush=True)
        if not self._events_f.closed:  # 백그라운드 작업이 세션 종료 뒤에 끝난 경우
            self._events_f.write(line + "\n")
            self._events_f.flush()

    def flush(self) -> None:
        """frames.csv를 디스크로 밀어낸다. 프로그램이 죽어도 잃는 로그를 줄이기 위함이다."""
        self._frames_f.flush()

    def write_results(self, timer: LapTimer) -> None:
        """통과·랩 기록을 매번 다시 써서, 중간에 프로그램이 죽어도 결과가 남게 한다."""
        with open(self.dir / "crossings.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["n", "frame_idx", "t_s", "t_prev_s", "frame_gap_ms", "wall_time",
                        "occluded_ratio", "run_start", "run_len", "void", "rec_start"])
            for c in timer.crossings:
                # 실제 통과는 t_prev와 t 사이이므로 이 간격이 통과 시각의 불확실 폭이다
                gap = "" if c.t_prev is None else f"{(c.t - c.t_prev) * 1000:.3f}"
                w.writerow([c.n, c.frame_idx, f"{c.t:.6f}", "" if c.t_prev is None else f"{c.t_prev:.6f}",
                            gap, kst(c.wall).isoformat(timespec="milliseconds"),
                            f"{c.occluded_ratio:.4f}", c.run_start, c.run_len, int(c.void), int(c.rec_start)])
        laps = timer.laps()
        best = best_of(laps)
        with open(self.dir / "laps.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["lap", "from_crossing", "to_crossing", "lap_time_s", "counted", "best", "after_time_up",
                        "note"])
            for lap in laps:
                w.writerow([lap.n, lap.start.n, lap.end.n, f"{lap.time:.6f}", int(lap.counted),
                            int(best is lap), int(lap.after_time_up), lap.note])
        (self.dir / "summary.txt").write_text(summary_text(timer, f"세션: {self.dir.name}", self.team),
                                              encoding="utf-8")

    def close(self, timer: LapTimer | None = None) -> None:
        """결과를 쓰고 녹화를 마친 뒤 파일을 닫는다."""
        if timer is not None:
            self.write_results(timer)
        # 큐에 남은 프레임을 다 쓴 뒤에 writer를 닫아야 영상 끝이 잘리지 않는다
        self._jobs.put(None)
        self._thread.join()
        if self._writer is not None:
            self._writer.release()
        if self.rec_dropped:
            self.log(f"[경고] 녹화 대기열 포화로 {self.rec_dropped}프레임이 영상에서 빠짐(계측에는 영향 없음)")
        self.log(f"세션 종료: 녹화 {self.rec_count}프레임")
        self._frames_f.close()
        self._events_f.close()

"""카메라 열기, 수동 제어 적용, 프레임 타임스탬프가 붙은 캡처 스레드, 녹화 파일 재생.

실시간(LiveSource)과 재생(FileSource)은 info와 start/read/stop을 똑같이 제공하므로, 계측 루프는 같은 방식으로
프레임을 받는다. 랩타임은 프레임 시각 t의 차이이므로 t의 품질이 곧 계측 정밀도다. 드라이버 타임스탬프는 프레임이
프로그램에 도착한 시각이 아니어서 처리가 잠깐 밀려도 흔들리지 않는다. 쓸 수 없을 때만 호스트 시각으로 대신한다.
"""
from __future__ import annotations

import csv
import queue
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import CameraConfig
from .devices import default_backend, identify_model, resolve_device

# 설정의 backend 이름 → OpenCV 상수. "auto"는 open_camera에서 OS별 기본값으로 바꾼 뒤 찾는다
BACKENDS = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "v4l2": cv2.CAP_V4L2, "any": cv2.CAP_ANY}


@dataclass
class Frame:
    """프레임 한 장과 그 시각들."""

    idx: int                 # 캡처 순번(0부터)
    t: float                 # 계측에 쓰는 시각(초). 카메라 타임스탬프 또는 호스트 시각
    cam_ms: float | None     # 드라이버가 준 프레임 타임스탬프(ms)
    host: float              # grab() 직후 time.perf_counter()
    image: np.ndarray        # BGR 영상 (H, W, 3)
    src_pos: int | None = None  # 재생 시 원본 영상 안의 프레임 번호
    wall: float | None = None   # 재생 시 녹화 당시 벽시계(epoch 초)


@dataclass
class CameraInfo:
    """실제로 열린 결과(요청값이 아니라 드라이버가 준 값). 세션 폴더의 camera.json에도 남는다."""

    backend: str             # 실제로 쓴 백엔드(auto를 푼 값). 재생이면 file
    index: int               # 장치 인덱스(재생이면 -1)
    name: str                # 장치 이름 또는 영상 파일 이름
    model: str               # 장치 이름으로 추정한 모델명
    width: int               # 실제 프레임 크기(px)
    height: int
    fourcc: str
    fps: float               # 드라이버가 보고한 fps
    ts_source: str           # camera | host | file | nominal(재생인데 frames.csv가 없어 fps로 계산)
    controls: dict = field(default_factory=dict)  # apply_controls 결과 {항목: (적용 값, 성공 여부)}


class CameraError(RuntimeError):
    """카메라나 영상을 열지 못했거나 프레임을 받지 못했을 때 올린다."""

    pass


def fourcc_str(v: float) -> str:
    """드라이버가 돌려준 FOURCC 정수를 'MJPG' 같은 글자로 바꾼다(글자가 안 되면 숫자 그대로)."""
    v = int(v)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() else str(v)


def open_camera(cfg: CameraConfig, warmup_frames: int = 30) -> tuple[cv2.VideoCapture, CameraInfo]:
    """설정대로 카메라를 열고 (캡처 객체, 실제 열린 결과)를 돌려준다. 실패하면 CameraError."""
    backend = default_backend() if cfg.backend == "auto" else cfg.backend
    index, dev = resolve_device(cfg.device, backend)
    cap = cv2.VideoCapture(index, BACKENDS[backend])
    if not cap.isOpened():
        raise CameraError(f"카메라 {index}({dev.name if dev else cfg.device})를 열지 못했습니다. "
                          "다른 앱(카메라 앱, Zoom, Logi Tune 등)이 사용 중인지 확인하세요.")
    # FOURCC를 해상도·fps보다 먼저 설정한다. 순서가 바뀌면 압축 없는 형식으로 협상돼 요청한 fps가 안 나올 수 있다
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.height)
    cap.set(cv2.CAP_PROP_FPS, cfg.fps)
    controls = apply_controls(cap, cfg, backend)

    # 시작 직후 프레임을 버리면서 시각을 모아, 드라이버 타임스탬프를 믿어도 되는지 판단한다
    samples = []
    for _ in range(warmup_frames):
        if not cap.grab():
            continue
        host = time.perf_counter()
        samples.append((cap.get(cv2.CAP_PROP_POS_MSEC), host))
    if len(samples) < warmup_frames // 2:
        cap.release()
        raise CameraError("카메라에서 프레임을 받지 못했습니다(요청한 해상도·fps를 지원하지 않거나 사용 중).")
    # 드라이버가 요청과 다른 크기를 줄 수 있으므로 실제 프레임에서 크기를 읽는다
    ok, img = cap.retrieve()
    h, w = img.shape[:2] if ok else (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    model = identify_model(dev) if dev else None
    info = CameraInfo(
        backend=backend, index=index, name=dev.name if dev else str(index),
        model=model.model if model else "알 수 없음", width=w, height=h,
        fourcc=fourcc_str(cap.get(cv2.CAP_PROP_FOURCC)), fps=cap.get(cv2.CAP_PROP_FPS),
        ts_source="camera" if camera_timestamps_usable(samples) else "host", controls=controls)
    return cap, info


def camera_timestamps_usable(samples: list[tuple[float, float]]) -> bool:
    """드라이버 타임스탬프가 증가하고 호스트 시각과 비슷한 간격이면 쓴다."""
    cams = [c for c, _ in samples]
    # 타임스탬프를 지원하지 않는 드라이버는 0 이하를 돌려준다
    if len(cams) < 5 or any(c <= 0 for c in cams):
        return False
    dc = [b - a for a, b in zip(cams, cams[1:])]
    dh = [(b - a) * 1000 for (_, a), (_, b) in zip(samples, samples[1:])]
    if any(d <= 0 for d in dc):
        return False
    # 간격의 중앙값으로 단위(ms)와 흐르는 속도가 실제 시간과 맞는지 본다. 몇 프레임이 늦어도 중앙값은 흔들리지 않는다
    ratio = statistics.median(dc) / max(statistics.median(dh), 1e-6)
    return 0.5 < ratio < 2.0


def apply_controls(cap: cv2.VideoCapture, cfg: CameraConfig, backend: str) -> dict:
    """노출·게인·초점·WB를 적용하고 각 항목의 성공 여부를 돌려준다.

    MSMF는 쓰기만 신뢰할 수 있다(OpenCV가 읽을 때 현재값 대신 기본값을 돌려줌).
    자동 노출·초점·WB가 움직이면 빈 트랙도 기준 영상과 달라져 차분 판정이 흔들리므로 가능하면 고정한다.
    """
    result = {}
    # AUTO_EXPOSURE 값은 백엔드마다 뜻이 다르다. V4L2는 3이 자동·1이 수동이고, 그 밖에는 1이 자동이다
    if cfg.exposure is None:
        result["exposure"] = ("auto", cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 3 if backend == "v4l2" else 1))
    else:
        if backend == "v4l2":
            cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        result["exposure"] = (cfg.exposure, cap.set(cv2.CAP_PROP_EXPOSURE, cfg.exposure))
    if cfg.gain is not None:
        result["gain"] = (cfg.gain, cap.set(cv2.CAP_PROP_GAIN, cfg.gain))
    if cfg.focus is None:
        result["focus"] = ("auto", cap.set(cv2.CAP_PROP_AUTOFOCUS, 1))
    else:
        if backend != "msmf":  # MSMF는 FOCUS를 쓰면 수동 플래그가 함께 설정된다
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
        result["focus"] = (cfg.focus, cap.set(cv2.CAP_PROP_FOCUS, cfg.focus))
    if cfg.wb_temperature is not None:
        if backend == "msmf":  # OpenCV MSMF는 CAP_PROP_TEMPERATURE를 VideoProcAmp_WhiteBalance(수동)로 쓴다
            ok = cap.set(cv2.CAP_PROP_TEMPERATURE, cfg.wb_temperature)
        else:
            cap.set(cv2.CAP_PROP_AUTO_WB, 0)
            ok = cap.set(cv2.CAP_PROP_WB_TEMPERATURE, cfg.wb_temperature)
        result["wb_temperature"] = (cfg.wb_temperature, ok)
    return result


class LiveSource:
    """별도 스레드에서 프레임을 계속 빼내 큐에 넣는다.

    MSMF 내부 큐는 3프레임뿐이라 처리 루프가 잠깐 늦어도 프레임이 버려지므로, 캡처를 처리와 분리한다.
    처리 루프까지 밀리면 put()이 막히고 그 사이 드라이버에서 프레임이 버려지는데,
    이는 타임스탬프 간격으로 드롭을 검출해 기록한다.
    """

    def __init__(self, cap: cv2.VideoCapture, info: CameraInfo, queue_size: int = 64):
        self.cap = cap
        self.info = info
        self.q: queue.Queue[Frame | None] = queue.Queue(maxsize=queue_size)
        self.error: str | None = None
        self.priority_raised = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)

    def start(self) -> "LiveSource":
        self._thread.start()
        return self

    def _run(self) -> None:
        self.priority_raised = _raise_thread_priority()
        use_cam = self.info.ts_source == "camera"
        idx = fails = 0
        while not self._stop.is_set():
            if not self.cap.grab():
                # 잠깐의 실패는 넘기고, 연속 100번 실패하면 연결이 끊긴 것으로 본다
                fails += 1
                if fails > 100:
                    self.error = "카메라 프레임 수신이 끊겼습니다."
                    break
                time.sleep(0.005)
                continue
            fails = 0
            # grab 직후에 잰다. retrieve(디코딩)에 걸리는 시간이 호스트 시각에 섞이지 않게 한다
            host = time.perf_counter()
            cam_ms = self.cap.get(cv2.CAP_PROP_POS_MSEC) if use_cam else None
            ok, img = self.cap.retrieve()
            if not ok:
                continue
            frame = Frame(idx, cam_ms / 1000.0 if use_cam else host, cam_ms, host, img)
            idx += 1
            # 큐가 차도 이미 받은 프레임은 버리지 않고 기다린다. timeout은 종료 요청을 확인하기 위함이다
            while not self._stop.is_set():
                try:
                    self.q.put(frame, timeout=0.2)
                    break
                except queue.Full:
                    pass
        self._put_end()

    def _put_end(self) -> None:
        """끝 표시(None)를 넣는다. 큐가 차서 못 넣어도 read()가 스레드 종료를 보고 None을 돌려준다."""
        try:
            self.q.put_nowait(None)
        except queue.Full:
            pass

    def read(self, timeout: float = 2.0) -> Frame | None:
        """다음 프레임. 끝이거나 오류면 None이고, 오류 내용은 self.error에 남는다."""
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            if not self._thread.is_alive():
                return None
            self.error = self.error or "카메라 프레임이 2초 이상 들어오지 않습니다."
            return None

    def stop(self) -> None:
        self._stop.set()
        while True:  # put()에서 막힌 스레드를 풀어준다
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=2)
        self.cap.release()


def _raise_thread_priority() -> bool:
    """현재 스레드 우선순위를 높인다(Windows). 녹화 인코딩·화면 표시와 CPU를 나눠 쓰다
    캡처가 3프레임 이상 밀리면 MSMF 큐가 통째로 비워져 프레임이 버려지기 때문이다."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32")
    # 64비트에서 핸들 값이 잘리지 않도록 반환형과 인자형을 지정한다
    k32.GetCurrentThread.restype = wintypes.HANDLE
    k32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    return bool(k32.SetThreadPriority(k32.GetCurrentThread(), 2))  # THREAD_PRIORITY_HIGHEST


class FileSource:
    """녹화 영상 재생. frames.csv(세션 로그)가 있으면 원래 프레임 타임스탬프를 쓴다."""

    def __init__(self, path: str | Path, frames_csv: str | Path | None = None, fps: float | None = None):
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise CameraError(f"영상을 열지 못했습니다: {path}")
        self.fps = fps or self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        # 영상 안 번호 → (캡처 순번, 계측 시각, 벽시계). 영상에 못 들어간 프레임은 rec_idx가 -1이라 건너뛰므로,
        # 녹화 중 프레임이 빠졌어도 영상의 각 프레임이 원래 시각을 찾아간다
        self.times: dict[int, tuple[int, float, float | None]] = {}
        if frames_csv:
            with open(frames_csv, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    if int(row["rec_idx"]) >= 0:
                        wall = float(row["wall"]) if row.get("wall") else None
                        self.times[int(row["rec_idx"])] = (int(row["frame_idx"]), float(row["t_s"]), wall)
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.info = CameraInfo("file", -1, Path(path).name, "녹화 영상", w, h,
                               fourcc_str(self.cap.get(cv2.CAP_PROP_FOURCC)), self.fps,
                               "file" if self.times else "nominal")
        self.error: str | None = None
        self._k = 0

    def start(self) -> "FileSource":
        return self

    def read(self, timeout: float = 0) -> Frame | None:
        """다음 프레임(끝이면 None). timeout은 LiveSource와 호출 모양을 맞추려는 것으로 쓰지 않는다."""
        ok, img = self.cap.read()
        if not ok:
            return None
        k = self._k
        self._k += 1
        # frames.csv에 없으면 명목 fps로 시각을 만든다. 프레임 누락이 있으면 실제 시각과 어긋나니 참고용이다
        idx, t, wall = self.times.get(k, (k, k / self.fps, None))
        return Frame(idx, t, None, time.perf_counter(), img, src_pos=k, wall=wall)

    def stop(self) -> None:
        self.cap.release()

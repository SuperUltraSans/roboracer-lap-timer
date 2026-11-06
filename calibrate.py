"""출발선 보정: 기준 영상 캡처, 테이프 위치 지정, 색·차분 임계값 설정.

lap_timer.py가 읽을 config.json과 기준 영상을 만든다. 아래 1~3단계를 차례로 거치며, 저장은 s를 눌렀을 때만 한다.

python calibrate.py                     # config.json이 있으면 불러와 수정, 없으면 새로 만듦
python calibrate.py --mode polyline     # 테이프 양 끝과 가운데 세 점을 찍는 방식(가는 테이프)
python calibrate.py --video sessions/raw_x/video.avi --start-frame 600   # 녹화 영상으로 보정
python calibrate.py --mode polyline --points "330,327;480,305;625,284" --snap --save   # 화면 없이 바로 저장

[1 미리보기] 빈 트랙이 보이게 한 뒤 SPACE → 30프레임 중앙값으로 기준 영상 캡처
    [ ] 노출 -/+   a 자동노출 전환   - = 게인   , . 초점(f 자동초점)   9 0 화이트밸런스
[2 선 지정]  quad: 테이프 네 모서리를 테두리를 따라 차례로 클릭
            polyline: 테이프 양 끝 근처를 대충 클릭하면 ±25 px 안에서 테이프를 찾아 세 점(끝·가운데·끝)이 맞춰짐
    드래그로 위치 수정, 오른쪽 클릭 또는 BACKSPACE로 삭제, c 전체 삭제,
    t 지금 양 끝 근처에서 테이프 다시 찾기(polyline), ENTER 확인 화면으로, s 바로 저장
    (선 끝은 덕트 밑동·배수구 덮개 같은 강한 경계에서 조금 떨어뜨려 찍는다)
[3 확인]     선을 손이나 차로 가려 보며 판정 확인
    [ ] 차분 임계값   ; ' 최소 연속 구간   , . 최소 가림 비율   k 색 판정 on/off   d 차분 판정 on/off
    s 저장   m 선 다시 지정   SPACE 기준 영상 다시 캡처   q 종료
"""
from __future__ import annotations

import argparse
import dataclasses
import sys
import time
from pathlib import Path

import laptimer  # noqa: F401  cv2보다 먼저 (MSMF 설정)
import cv2
import numpy as np

from laptimer import ui
from laptimer.camera import CameraError, apply_controls, open_camera
from laptimer.config import Config
from laptimer.detector import DIFF_THRESHOLD_MAX, LineDetector, auto_color_range, auto_diff_threshold, bgr_to_hsv
from laptimer.geometry import build_layout, ends_and_middle, find_tape, snap_to_tape
from laptimer.paths import app_dir, stop_requested

ROOT = app_dir()
WIN = "RoboRacer calibrate"
REF_FRAMES = 30  # 기준 영상 중앙값에 쓸 프레임 수(60 fps에서 0.5초)


class Source:
    """보정용 영상 입력: 카메라 / 정지 영상 / 동영상(반복)."""

    def __init__(self, cfg: Config, image: str | None, video: str | None, start_frame: int = 0):
        self.cap = None
        self.image = None
        self.backend = None  # 카메라를 연 경우에만 값이 있다(live 판단에 쓴다)
        self.fps_meas = 0.0
        self._grabs: list[float] = []  # 최근 1초의 grab 시각(실측 fps 계산용)
        if image:
            self.image = cv2.imread(image)
            if self.image is None:
                raise SystemExit(f"영상을 읽지 못했습니다: {image}")
            self.label = Path(image).name
        elif video:
            self.cap = cv2.VideoCapture(video)
            if not self.cap.isOpened():
                raise SystemExit(f"영상을 열지 못했습니다: {video}")
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            self.label = f"{Path(video).name} from frame {start_frame}"
        else:
            try:
                self.cap, info = open_camera(cfg.camera)
            except (CameraError, LookupError) as e:
                raise SystemExit(f"[오류] {e}")
            self.backend = info.backend
            self.label = (f"{info.name} [{info.model}] {info.width}x{info.height} "
                          f"drv {info.fps:.0f}fps ts={info.ts_source}")
            print(f"카메라: {self.label}\n제어 적용 결과: {info.controls}")

    @property
    def live(self) -> bool:
        """실제 카메라인지. 제어값 적용과 실측 fps는 카메라일 때만 의미가 있다."""
        return self.backend is not None

    def _next(self) -> np.ndarray:
        """다음 프레임. 파일 영상은 끝나면 처음으로 되감아 반복한다."""
        ok, img = self.cap.read()
        if not ok and not self.live:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
        if not ok:
            raise SystemExit("프레임을 읽지 못했습니다.")
        return img

    def read(self) -> np.ndarray:
        """화면에 보여 줄 프레임 한 장."""
        if self.image is not None:
            return self.image
        if not self.live:
            return self._next()
        # 화면 갱신보다 카메라가 빠르므로 쌓인 프레임을 grab으로 비우면서 실측 fps를 잰다
        for _ in range(3):
            if self.cap.grab():
                self._grabs.append(time.perf_counter())
        self._grabs = [t for t in self._grabs if self._grabs[-1] - t <= 1.0]
        if len(self._grabs) > 1:
            self.fps_meas = (len(self._grabs) - 1) / (self._grabs[-1] - self._grabs[0])
        ok, img = self.cap.retrieve()
        if not ok:
            raise SystemExit("프레임을 읽지 못했습니다.")
        return img

    def capture_reference(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """빈 트랙 REF_FRAMES장을 모아 중앙값을 기준 영상으로 쓴다(지나가는 물체·노이즈 제거).
        (기준 영상, 모은 프레임들)을 돌려주며, 프레임들은 자동 임계값 계산에 쓴다."""
        if self.image is not None:
            return self.image.copy(), [self.image]
        frames = [self._next() for _ in range(REF_FRAMES)]
        return np.median(np.stack(frames), axis=0).astype(np.uint8), frames

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()


def adjust_camera(cfg: Config, src: Source, key: int) -> bool:
    """미리보기 단계의 카메라 수동 제어. 값이 바뀌었으면 True."""
    c = cfg.camera
    if key in (ord("["), ord("]")):
        # 노출은 Windows 기준 log2(초) 단위: -7은 약 7.8 ms. 짧을수록 움직이는 차가 덜 번지지만 화면이 어두워진다
        c.exposure = float(np.clip((c.exposure if c.exposure is not None else -7) + (1 if key == ord("]") else -1),
                                   -14, 0))
    elif key == ord("a"):
        c.exposure = None if c.exposure is not None else -7.0
    elif key in (ord("-"), ord("=")):
        c.gain = float(np.clip((c.gain or 0) + (16 if key == ord("=") else -16), 0, 255))
    elif key in (ord(","), ord(".")):
        c.focus = float(np.clip((c.focus if c.focus is not None else 0) + (5 if key == ord(".") else -5), 0, 255))
    elif key == ord("f"):
        c.focus = None
    elif key in (ord("9"), ord("0")):
        c.wb_temperature = float(np.clip((c.wb_temperature or 4500) + (250 if key == ord("0") else -250),
                                         2000, 7500))
    else:
        return False
    if src.live:  # 파일 입력이면 값만 바뀌고 화면은 그대로다
        apply_controls(src.cap, c, src.backend)
    return True


def camera_text(cfg: Config) -> str:
    """미리보기에 보여 줄 현재 카메라 제어값 한 줄."""
    c = cfg.camera
    # Windows 노출 단위(log2 초)를 ms로 바꿔 함께 보여 준다
    exp = "auto" if c.exposure is None else f"{c.exposure:g} ({2 ** c.exposure * 1000:.1f}ms)"
    return (f"exposure {exp}  gain {'-' if c.gain is None else f'{c.gain:g}'}  "
            f"focus {'auto' if c.focus is None else f'{c.focus:g}'}  "
            f"WB {'-' if c.wb_temperature is None else f'{c.wb_temperature:g}K'}")


def show(img, scale: float, lines: list[tuple[str, tuple]], extra=None) -> np.ndarray:
    """img를 scale배로 줄이고 안내 글자를 얹어 창에 띄운다. 그린 화면을 돌려줘 돋보기 등을 덧그릴 수 있게 한다.
    extra는 아래에 붙일 띠 뷰로, 줄인 화면과 폭이 같아야 한다."""
    # 아래에 붙이는 띠 뷰의 폭은 int(폭 * scale)이다. fx, fy로 줄이면 반올림돼 1 px 달라질 수 있어 크기를 직접 정한다
    size = (int(img.shape[1] * scale), int(img.shape[0] * scale))
    view = cv2.resize(img, size, interpolation=cv2.INTER_AREA) if scale != 1 else img.copy()
    y = 26
    for s, color in lines:
        ui.text(view, s, (10, y), 0.55, color)
        y += 24
    if extra is not None:
        view = np.vstack([view, extra])
    cv2.imshow(WIN, view)
    return view


def add_point(cfg: Config, pts: list, x: float, y: float) -> int | None:
    """빈 곳을 클릭했을 때 점을 더하고 그 번호를 돌려준다. quad는 네 점, polyline은 세 점까지(넘으면 None)."""
    if len(pts) >= (4 if cfg.line.mode == "quad" else 3):
        return None
    pts.append([x, y])
    return len(pts) - 1


def finish_point(cfg: Config, pts: list, reference: np.ndarray, added: bool) -> str | None:
    """점을 놓았을 때 polyline 점 정리. 양 끝 두 점이 막 찍혔으면 그 근처에서 테이프를 찾아 세 점을 맞춘다
    (대충 찍어도 됨). 손으로 끌어 옮긴 점은 그대로 두고 [끝, 가운데, 끝] 순서만 다시 맞춘다.
    화면에 보여 줄 결과 문구를 돌려준다(할 일이 없었으면 None)."""
    if cfg.line.mode != "polyline":
        return None
    note = None
    if added and len(pts) == 2:
        note = fit_line(pts, reference)
    pts[:] = ends_and_middle(pts)
    return note


def fit_line(pts: list, reference: np.ndarray) -> str:
    """양 끝 점(대충 찍은 위치) 근처 ±25 px에서 테이프를 찾아 pts를 [끝, 가운데, 끝]으로 바꾼다.
    못 찾으면 예전처럼 ±6 px 안에서 테이프 중심으로만 붙인다. 화면용(영문) 결과 문구를 돌려준다."""
    a, b = np.asarray(ends_and_middle(pts), dtype=np.float64)[[0, -1]]
    try:
        found = find_tape(reference, a, b)
    except ValueError as e:
        print(f"테이프 자동 찾기 실패: {e} → 찍은 점 근처(±6 px)에서만 맞춥니다")
        pts[:] = snap_to_tape(reference, [a, (a + b) / 2, b])
        return "tape not found near the clicks - click closer to both tape ends"
    pts[:] = found
    cover = np.linalg.norm(np.subtract(found[-1], found[0])) / np.linalg.norm(b - a)
    if cover < 0.85:  # 찍은 길이보다 테이프가 훨씬 짧게 보임: 선 위에 차·사람이 있었거나 테이프가 가려짐
        print(f"[주의] 찍은 길이의 {cover * 100:.0f}%에서만 테이프가 보여 그만큼만 썼습니다. 선 위에 무엇이 있으면 "
              "치운 뒤 SPACE로 기준 영상을 다시 찍으세요")
        return (f"line fitted, but only {cover * 100:.0f}% of the clicked length shows tape - "
                "something on the line? clear it and SPACE")
    return "line fitted to the tape (drag to adjust, t: fit again)"


def try_layout(cfg: Config, pts, size):
    """pts로 샘플 배치를 만든다. 점이 모자라거나 잘못됐으면 None(찍는 도중 매 프레임 불리므로 예외를 내지 않는다)."""
    need = 4 if cfg.line.mode == "quad" else 2
    if len(pts) < need:
        return None
    try:
        # cfg.line은 저장할 때만 바꾸므로 사본으로 만든다
        return build_layout(dataclasses.replace(cfg.line, points=[list(map(float, p)) for p in pts]), size)
    except (ValueError, np.linalg.LinAlgError):
        return None


def auto_thresholds(cfg: Config, layout, reference: np.ndarray, frames: list[np.ndarray]) -> str:
    """빈 트랙 프레임들의 샘플점 색으로 HSV 범위와 차분 임계값을 정한다."""
    det = LineDetector(layout, cfg.color, cfg.diff, cfg.decision, reference)
    colors = np.concatenate([det.core_color(f) for f in frames + [reference]])
    for k, v in auto_color_range(bgr_to_hsv(colors)).items():
        setattr(cfg.color, k, v)
    # 기준 영상 자신과의 차이는 0이므로 잡음은 frames로만 잰다
    noise = np.concatenate([det.diff_values(det.pixels(f)) for f in frames])
    cfg.diff.threshold = round(auto_diff_threshold(noise), 1)
    p999 = float(np.percentile(noise, 99.9))
    note = (f"HSV H[{cfg.color.h_lo},{cfg.color.h_hi}] S[{cfg.color.s_lo},{cfg.color.s_hi}] "
            f"V[{cfg.color.v_lo},{cfg.color.v_hi}]  diff thr {cfg.diff.threshold} "
            f"(empty-track noise p99.9 {p999:.1f}, max {noise.max():.1f})")
    # auto_diff_threshold(잡음의 3배)가 상한에 잘렸는지 같은 식으로 확인한다
    if 3 * p999 > DIFF_THRESHOLD_MAX:
        print(f"[경고] 기준 영상을 찍는 동안 선 근처가 많이 바뀌었습니다(잡음 {p999:.1f}). 사람·물체가 움직였을 수 있어 "
              f"차분 임계값을 {DIFF_THRESHOLD_MAX:g}에서 잘랐습니다. 선 주변을 비우고 SPACE로 기준 영상을 다시 찍으세요.")
        note += f"  NOISY: capped at {DIFF_THRESHOLD_MAX:g} - clear the line, SPACE to re-capture"
    return note


def save(cfg: Config, cfg_path: Path, pts, reference: np.ndarray) -> None:
    """선 좌표와 기준 영상을 함께 저장한다. 좌표는 이 기준 영상에서 찍은 것이라 둘은 항상 짝이어야 한다."""
    cfg.line.points = [list(map(float, p)) for p in pts]
    cfg.save(cfg_path)
    ref_path = cfg.reference_path(cfg_path)
    cv2.imwrite(str(ref_path), reference)
    print(f"저장: {cfg_path}, {ref_path}")


def main() -> None:
    """인자를 읽어 설정을 준비하고, 화면 없이 바로 저장하거나(--save) 세 단계 보정 화면을 돌린다."""
    # 콘솔 인코딩에 없는 글자를 출력해도 죽지 않게 한다
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--mode", choices=["quad", "polyline"])
    ap.add_argument("--samples", type=int, help="샘플점 수 (기본 64)")
    ap.add_argument("--camera", help="카메라 이름 일부 또는 인덱스 (기본: 설정값 BRIO)")
    ap.add_argument("--image", help="정지 영상으로 보정")
    ap.add_argument("--video", help="동영상으로 보정")
    ap.add_argument("--start-frame", type=int, default=0, help="동영상에서 기준 영상을 잡을 시작 프레임")
    ap.add_argument("--points", help='선 좌표 "x,y;x,y;..." (주면 2단계 클릭을 건너뜀)')
    ap.add_argument("--snap", action="store_true",
                    help="polyline: --points의 양 끝(대충 찍어도 됨) 근처에서 테이프를 찾아 맞춤")
    ap.add_argument("--save", action="store_true", help="화면 없이 기준 영상 캡처·자동 임계값 후 바로 저장")
    ap.add_argument("--display-scale", type=float, help="화면 배율 (기본: 화면에 맞게 자동)")
    a = ap.parse_args()

    # ------------------------------------------------------------ 설정·입력 준비
    cfg_path = Path(a.config).resolve()
    cfg = Config.load(cfg_path) if cfg_path.exists() else Config()
    if a.mode and a.mode != cfg.line.mode:
        cfg.line.mode, cfg.line.points = a.mode, []  # 방식이 다르면 점의 의미도 달라(네 모서리 / 중심선) 옛 좌표를 버린다
    if a.samples:
        cfg.line.num_samples = a.samples
    if a.camera:
        cfg.camera.device = a.camera
    # 선 좌표 작업본. 저장할 때까지 cfg에 넣지 않고, add_point·fit_line·마우스 콜백이 이 리스트를 제자리에서 고친다
    pts: list[list[float]] = [list(p) for p in cfg.line.points]
    if a.points:
        pts = [[float(v) for v in p.split(",")] for p in a.points.split(";")]
    if cfg.line.mode == "polyline":
        pts = ends_and_middle(pts)  # 예전 보정처럼 점이 여러 개면 양 끝과 가운데만 남긴다
    src = Source(cfg, a.image, a.video, a.start_frame)

    # ------------------------------------------------------------ --save: 화면 없이 캡처 → 자동 임계값 → 저장
    if a.save:
        reference, frames = src.capture_reference()
        src.close()
        if a.snap and cfg.line.mode == "polyline":
            print("테이프 맞추기:", fit_line(pts, reference))
        layout = try_layout(cfg, pts, (reference.shape[1], reference.shape[0]))
        if layout is None:
            raise SystemExit("선 좌표가 올바르지 않습니다(--points 확인).")
        print("자동 임계값:", auto_thresholds(cfg, layout, reference, frames))
        save(cfg, cfg_path, pts, reference)
        det = LineDetector(layout, cfg.color, cfg.diff, cfg.decision, reference).process(reference)
        print(f"기준 영상 판정: 가려진 비율 {det.occluded_ratio * 100:.1f}% (0이어야 정상)")
        # 화면 없이 저장했으므로 결과를 눈으로 볼 수 있는 그림을 남긴다
        check = reference.copy()
        ui.draw_layout(check, layout, det)
        check = np.vstack([check, ui.strip_panel(reference, layout, det, check.shape[1])])
        check_path = cfg_path.parent / "calibration_check.png"
        cv2.imwrite(str(check_path), check)
        print(f"확인용 영상: {check_path}")
        return

    # ------------------------------------------------------------ 보정 화면 준비
    fh, fw = src.read().shape[:2]
    # 창이 화면에 들어가게 자동 배율 (quad 모드는 아래에 띠 뷰가 붙어 더 높다)
    # 134 = 띠 뷰 최대 높이 120 + 샘플 상태 막대 14, 14 = 상태 막대만
    scale = a.display_scale or ui.fit_scale(fw, fh + (134 if cfg.line.mode == "quad" else 14))
    # 마우스 콜백과 주고받는 값. drag는 끄는 점 번호, added는 방금 새로 찍은 점인지, note는 테이프 맞추기 결과 문구
    mouse = {"pos": (0, 0), "drag": None, "added": False, "note": None}
    phase = "preview"
    reference, ref_frames = None, []  # 1단계 SPACE에서 채운다
    layout = detector = None
    # note는 3단계 화면의 문구, dirty는 저장하지 않은 변경이 있는지, saved_at은 저장 문구를 초록으로 보여 줄 기준 시각
    note, dirty, saved_at = camera_text(cfg), False, 0.0

    def on_mouse(event, x, y, flags, _):
        """2단계에서 점을 찍고 끌고 지운다. 콜백 좌표는 화면 기준이라 영상 좌표로 바꿔 쓴다."""
        if phase != "mark":
            return
        x, y = x / scale, y / scale
        mouse["pos"] = (int(x), int(y))
        near = min(range(len(pts)), key=lambda i: np.hypot(pts[i][0] - x, pts[i][1] - y), default=None)
        dist = np.hypot(pts[near][0] - x, pts[near][1] - y) if near is not None else 1e9
        if event == cv2.EVENT_LBUTTONDOWN:
            # 화면 기준 10 px 안에 점이 있으면 그 점을 잡고, 없으면 새 점을 찍는다
            mouse["added"] = dist > 10 / scale
            mouse["drag"] = add_point(cfg, pts, x, y) if mouse["added"] else near
        elif event == cv2.EVENT_MOUSEMOVE and mouse["drag"] is not None:
            pts[mouse["drag"]] = [x, y]
        elif event == cv2.EVENT_LBUTTONUP:
            if mouse["drag"] is not None:
                mouse["note"] = finish_point(cfg, pts, reference, mouse["added"]) or mouse["note"]
            mouse["drag"] = None
        elif event == cv2.EVENT_RBUTTONDOWN and dist <= 15 / scale:
            pts.pop(near)

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.moveWindow(WIN, 0, 0)
    ui.disable_ime(WIN)  # 한글 입력 상태에서도 단축키가 먹게 한다
    cv2.setMouseCallback(WIN, on_mouse)
    print(__doc__)  # 키 안내. 모듈 docstring을 고치면 이 출력과 --help도 함께 바뀐다
    try:
        while not stop_requested():
            # ---------------------------------------------------- 1단계: 미리보기 → SPACE로 기준 영상 캡처
            if phase == "preview":
                img = src.read()
                view = img.copy()
                prev_layout = try_layout(cfg, pts, (img.shape[1], img.shape[0]))
                if prev_layout is not None:
                    ui.draw_layout(view, prev_layout)
                lines = [("[1/3 PREVIEW] empty track -> SPACE: capture reference   q: quit", ui.YELLOW),
                         (src.label, ui.GRAY),
                         (camera_text(cfg) + (f"   measured {src.fps_meas:.1f} fps" if src.live else ""), ui.WHITE),
                         ("[ ] exposure  a auto-exp  - = gain  , . focus  f autofocus  9 0 WB", ui.GRAY)]
                show(view, scale, lines)
                key = ui.read_key(1)
                if key == ord(" "):
                    print("기준 영상 캡처 중...")
                    reference, ref_frames = src.capture_reference()
                    phase = "mark"
                elif key in (ord("q"), 27):
                    break
                elif adjust_camera(cfg, src, key):
                    dirty = True

            # ---------------------------------------------------- 2단계: 선 지정 (점 찍기는 on_mouse가 처리)
            elif phase == "mark":
                view = reference.copy()
                size = (view.shape[1], view.shape[0])
                ok_layout = try_layout(cfg, pts, size)
                if ok_layout is not None:
                    ui.draw_layout(view, ok_layout)
                elif len(pts) >= 2:  # 아직 배치를 못 만드는 중간 상태(quad 점 2~3개): 찍은 점만 이어 그린다
                    cv2.polylines(view, [np.rint(pts).astype(np.int32).reshape(-1, 1, 2)], False, ui.YELLOW, 1)
                for i, (x, y) in enumerate(pts):
                    cv2.circle(view, (int(round(x)), int(round(y))), 4, ui.ORANGE, 1, cv2.LINE_AA)
                    ui.text(view, str(i + 1), (x + 6, y - 6), 0.5, ui.ORANGE)
                how = ("click the 4 tape corners in order around the strip" if cfg.line.mode == "quad"
                       else "click near both tape ends (rough is OK) - the line is fitted to the tape")
                lines = [(f"[2/3 MARK LINE] {how}", ui.YELLOW),
                         (f"points {len(pts)}/{4 if cfg.line.mode == 'quad' else 3}   drag: move   "
                          "right-click/BACKSPACE: delete   c: clear   t: fit to tape   ENTER: check   s: save   "
                          "SPACE: back", ui.WHITE)]
                if mouse["note"]:
                    # fit_line 문구로 성공(초록)과 주의(주황)를 가른다. 문구를 바꾸면 여기도 고쳐야 한다
                    lines.append((mouse["note"], ui.GREEN if mouse["note"].startswith("line fitted to") else ui.ORANGE))
                strip = ui.strip_panel(reference, ok_layout, None, int(view.shape[1] * scale)) \
                    if ok_layout is not None else None
                shown = show(view, scale, lines, strip)
                mx, my = mouse["pos"]
                mag = ui.magnifier(reference, mx, my)
                # 돋보기가 커서를 가리지 않게 커서 반대쪽에 놓는다
                ox = 10 if mx * scale > shown.shape[1] / 2 else shown.shape[1] - mag.shape[1] - 10
                ui.paste(shown, mag, ox, 70)
                cv2.imshow(WIN, shown)
                key = ui.read_key(15)
                if key == 8 and pts:  # 8 = BACKSPACE (13 = ENTER, 27 = ESC)
                    pts.pop()
                elif key == ord("c"):
                    pts.clear()
                    mouse["note"] = None
                elif key == ord("t") and cfg.line.mode == "polyline" and len(pts) >= 2:
                    mouse["note"] = fit_line(pts, reference)
                elif key == ord(" "):
                    phase = "preview"
                elif key in (ord("q"), 27):
                    break
                elif key in (13, ord("s")) and ok_layout is not None:
                    # 임계값은 선 위의 색·잡음으로 재므로 선이 정해지는 이때 자동으로 잰다
                    layout = ok_layout
                    note = auto_thresholds(cfg, layout, reference, ref_frames)
                    print("자동 임계값:", note)
                    detector = LineDetector(layout, cfg.color, cfg.diff, cfg.decision, reference)
                    phase, dirty = "check", True
                    if key == ord("s"):  # 선 지정 단계에서 바로 저장하고 확인 화면으로
                        save(cfg, cfg_path, pts, reference)
                        note, dirty, saved_at = f"SAVED {cfg_path.name} + {cfg.reference_image}", False, time.time()

            # ---------------------------------------------------- 3단계: 판정 확인·임계값 조정·저장
            elif phase == "check":
                img = src.read()
                det = detector.process(img)
                view = img.copy()
                ui.draw_layout(view, layout, det)
                d = cfg.decision
                status = "OCCLUDED" if det.occluded else "INTACT" if det.intact else "PARTIAL"
                color = ui.RED if det.occluded else ui.GREEN if det.intact else ui.ORANGE
                lines = [("[3/3 CHECK] cover the line by hand/car to test.  s: save  m: re-mark  "
                          "SPACE: new reference  q: quit", ui.YELLOW),
                         (f"{status}   hidden {det.occluded_ratio * 100:.1f}%  run {det.max_run}   "
                          f"color fails {int((~det.color_ok).sum())}  diff max {det.diff.max():.1f}", color),
                         (f"[ ] diff thr {cfg.diff.threshold:g} ({'on' if cfg.diff.enabled else 'OFF'})   "
                          f"; ' min run {d.min_run}   , . min ratio {d.min_occluded_ratio:.2f}   "
                          f"k color {'on' if cfg.color.enabled else 'OFF'}   d diff on/off", ui.WHITE),
                         # 저장 직후 3초는 초록, auto_thresholds의 NOISY 문구면 주황
                         (note, ui.GREEN if time.time() - saved_at < 3 else
                          ui.ORANGE if "NOISY" in note else ui.GRAY)]
                if cfg.diff.enabled and cfg.diff.threshold > DIFF_THRESHOLD_MAX:
                    lines.append((f"diff thr {cfg.diff.threshold:g} is TOO HIGH (normal 40-60): dark cars on dark tape "
                                  "will be missed", ui.RED))
                show(view, scale, lines, ui.strip_panel(img, layout, det, int(view.shape[1] * scale)))
                key = ui.read_key(1)
                # 아래 값들은 cfg를 직접 바꾼다. 판정기가 같은 cfg를 보고 있어 다음 프레임부터 바로 적용된다
                if key in (ord("["), ord("]")):
                    cfg.diff.threshold = max(5.0, cfg.diff.threshold + (5 if key == ord("]") else -5))
                elif key in (ord(";"), ord("'")):
                    d.min_run = max(1, d.min_run + (1 if key == ord("'") else -1))
                elif key in (ord(","), ord(".")):
                    d.min_occluded_ratio = round(float(np.clip(
                        d.min_occluded_ratio + (0.01 if key == ord(".") else -0.01), 0.01, 0.9)), 2)
                    # 온전 기준을 가려짐 기준의 절반 이하로 두어, 경계에서 두 판정이 오락가락하지 않게 한다
                    d.clear_ratio = min(d.clear_ratio, d.min_occluded_ratio / 2)
                elif key == ord("k"):
                    cfg.color.enabled = not cfg.color.enabled
                elif key == ord("d"):
                    cfg.diff.enabled = not cfg.diff.enabled
                elif key == ord("m"):
                    phase = "mark"
                    continue
                elif key == ord(" "):
                    print("기준 영상 다시 캡처 중...")
                    reference, ref_frames = src.capture_reference()
                    note = auto_thresholds(cfg, layout, reference, ref_frames)
                    detector = LineDetector(layout, cfg.color, cfg.diff, cfg.decision, reference)
                elif key == ord("s"):
                    save(cfg, cfg_path, pts, reference)
                    note, dirty, saved_at = f"SAVED {cfg_path.name} + {cfg.reference_image}", False, time.time()
                    continue
                elif key in (ord("q"), 27):
                    break
                else:
                    continue
                dirty = True  # 여기까지 오는 것은 값을 바꾼 키뿐이다
    finally:
        src.close()
        cv2.destroyAllWindows()
    if dirty:
        print("※ 저장하지 않고 종료했습니다(3단계에서 s 키로 저장).")


if __name__ == "__main__":
    main()

"""OpenCV 화면 그리기. (Hershey 글꼴은 한글을 못 그리므로 화면 문구는 영문. 팀 이름만 utext로 맑은 고딕)

계측 창·관람용 화면·보정 창이 함께 쓰는 부품을 모았다. 그리기 함수는 이미지(np.ndarray)에 그리거나
이미지를 만들어 돌려줄 뿐 판정·시각 계산에 관여하지 않는다. 키 입력(read_key)과 창 제어(disable_ime 등)도 여기 있다.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from .detector import Detection
from .geometry import SampleLayout, strip_height, strip_view
from .timing import LapTimer, State, best_of, format_time, kst

# 색은 모두 OpenCV 순서인 BGR이다
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (94, 215, 37)
RED = (60, 60, 255)
YELLOW = (0, 220, 255)
ORANGE = (0, 150, 255)
GRAY = (150, 146, 140)
LIGHT = (214, 210, 205)        # 어두운 바탕 위의 보조 글자
BAR_BG = (25, 23, 19)          # 상태 줄·하단·패널의 바탕
PANEL_BG = BAR_BG
CARD_BG = (40, 36, 31)         # LAST·BEST 칸
BEST_ROW_BG = (40, 66, 28)     # 랩 목록의 최고 랩 줄
LINE_COLOR = (62, 56, 50)      # 구분선
# 판정 상태 알약
PILL_IDLE = (138, 130, 125)
PILL_ARMED = (60, 148, 29)
PILL_CONFIRM = (34, 38, 254)
PILL_LOCKOUT = (0, 119, 185)
# 영상 위 알림 띠
NOTE_OK = (53, 148, 28)
NOTE_WARN = (0, 119, 185)
NOTE_ERROR = (40, 40, 210)
NOTE_INFO = (120, 80, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def work_area() -> tuple[int, int] | None:
    """창을 놓을 수 있는 화면 영역(작업 표시줄 제외) 크기. Windows 배율이 적용된 논리 px. 알 수 없으면 None."""
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    r = wintypes.RECT()
    if not ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(r), 0):  # SPI_GETWORKAREA
        return None
    return r.right - r.left, r.bottom - r.top


def fit_scale(scaled_w: float, scaled_h: float, fixed_w: float = 0, fixed_h: float = 0,
              margin: tuple[int, int] = (16, 48)) -> float:
    """영상 부분(scaled)을 줄여 창 전체가 화면에 들어가게 하는 배율. 패널 등 고정 크기는 빼고 계산한다.

    예) 화면 배율(DPI)이 높으면 작업 영역이 실제 해상도보다 작아져, 1280 영상 + 380 패널은 그대로 두면 오른쪽이 잘린다.
    """
    area = work_area()
    if area is None:
        return 1.0
    # margin은 창 테두리·제목 표시줄 몫. 확대는 하지 않고, 영상을 못 알아볼 만큼 줄지 않게 0.3배에서 멈춘다
    return max(0.3, min(1.0, (area[0] - margin[0] - fixed_w) / scaled_w,
                        (area[1] - margin[1] - fixed_h) / scaled_h))


# 두벌식 자판에서 영문 키 자리의 한글 자모 → 영문 소문자
# 쌍자음과 ㅒ·ㅖ는 같은 키에 Shift를 누른 것이므로 같은 영문 키로 본다
_HANGUL_KEYS = {ord(h): ord(e) for h, e in zip("ㅂㅈㄷㄱㅅㅛㅕㅑㅐㅔㅁㄴㅇㄹㅎㅗㅓㅏㅣㅋㅌㅊㅍㅠㅜㅡㅃㅉㄸㄲㅆㅒㅖ",
                                                 "qwertyuiopasdfghjklzxcvbnmqwertop")}


def disable_ime(window_name: str) -> bool:
    """OpenCV 창의 입력기(IME)를 끈다.

    한글 입력 상태에서는 s·q 같은 글자 키가 ㄴ·ㅂ으로 들어가 OpenCV가 다른 키로 읽는다(보정의 s 저장이 안 먹던 원인).
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    u = ctypes.windll.user32
    u.FindWindowW.restype = wintypes.HWND
    u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    # 창 핸들은 포인터 크기라 restype·argtypes를 지정해야 64비트에서 잘리지 않는다.
    # OpenCV는 핸들을 주지 않으므로 제목으로 찾는다. 따라서 창을 만든 뒤에 불러야 한다
    hwnd = u.FindWindowW(None, window_name)
    if not hwnd:
        return False
    imm = ctypes.windll.imm32
    imm.ImmAssociateContextEx.argtypes = [wintypes.HWND, wintypes.HANDLE, wintypes.DWORD]
    return bool(imm.ImmAssociateContextEx(hwnd, None, 0x0001))  # IACE_CHILDREN, 컨텍스트 NULL = 입력기 끔


def focus_window(window_name: str) -> bool:
    """OpenCV 창을 앞으로 가져와 입력 포커스를 준다(다른 창을 새로 띄운 뒤 계측 창으로 되돌릴 때)."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    u = ctypes.windll.user32
    u.FindWindowW.restype = wintypes.HWND
    u.FindWindowW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR]
    u.SetForegroundWindow.argtypes = [wintypes.HWND]
    hwnd = u.FindWindowW(None, window_name)
    # Windows의 포그라운드 잠금 규칙에 걸리면 거절될 수 있어 성공 여부를 돌려준다
    return bool(hwnd) and bool(u.SetForegroundWindow(hwnd))


def wheel_delta(flags: int) -> int:
    """마우스 휠 이벤트 flags의 휠 값(위로 굴리면 +, 아래로 굴리면 −).

    OpenCV 5 Python 바인딩에는 getMouseWheelDelta가 없어 상위 16비트(부호 있음)를 직접 꺼낸다.
    """
    d = (flags >> 16) & 0xFFFF
    return d - 0x10000 if d >= 0x8000 else d


def read_key(delay: int) -> int:
    """cv2.waitKey 대신 쓴다. 대문자(Caps Lock)와 한글 자모를 영문 소문자 키로 맞춘다. 키가 없으면 255."""
    # waitKey는 하위 8비트만 남겨 자모 코드가 엉뚱한 글자가 되므로, 전체 코드를 받아 먼저 바꾼 뒤 8비트로 줄인다
    k = cv2.waitKeyEx(delay)
    if k == -1:
        return 255
    k = _HANGUL_KEYS.get(k, k) & 0xFF
    return k + 32 if ord("A") <= k <= ord("Z") else k


def text(img, s: str, org, scale: float = 0.55, color=WHITE, thick: int = 1) -> None:
    """검은 외곽선을 두른 글자를 그린다(밝은 영상 위에서도 읽히게). org는 글자 왼쪽 아래."""
    x, y = int(org[0]), int(org[1])
    # 외곽선은 같은 굵기로 비켜 그린다. OpenCV 5는 굵기에 따라 글자 폭이 달라져 두꺼운 외곽선이 뒤로 삐져나온다
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, s, (x + dx, y + dy), FONT, scale, BLACK, thick, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, color, thick, cv2.LINE_AA)


def label(img, s: str, org, scale: float = 0.55, color=WHITE, thick: int = 1) -> None:
    """어두운 바탕 위의 글자. 영상 위가 아니므로 외곽선을 두르지 않는다. org는 글자 왼쪽 아래."""
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, color, thick, cv2.LINE_AA)


def text_width(s: str, scale: float, thick: int = 1) -> int:
    return cv2.getTextSize(s, FONT, scale, thick)[0][0]


def rounded(img, rect: tuple[int, int, int, int], fill, radius: int | None = None) -> None:
    """채운 둥근 사각형. radius를 주지 않으면 양 끝이 반원인 알약 모양이다."""
    x0, y0, x1, y1 = rect
    r = min((y1 - y0) // 2, (x1 - x0) // 2, (y1 - y0) // 2 if radius is None else radius)
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), fill, -1)
    cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), fill, -1)
    for c in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(img, c, r, fill, -1, cv2.LINE_AA)


_UFONT: list = []  # 글꼴 캐시. 비어 있으면 아직 안 찾음, [None]이면 찾아봤지만 없음


def _ufont():
    """한글을 그릴 글꼴(맑은 고딕). 없으면 None."""
    if not _UFONT:
        path = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "malgunbd.ttf"
        try:
            _UFONT.append(cv2.FontFace(str(path)) if path.exists() else None)
        except (cv2.error, AttributeError):  # FontFace는 OpenCV 5부터 있다
            _UFONT.append(None)
    return _UFONT[0]


def utext(img, s: str, org, size: int, color=WHITE, max_w: int | None = None) -> None:
    """한글 등 유니코드 글자(팀 이름)를 그린다. org는 글자 왼쪽 아래, size는 글자 높이(px).
    max_w보다 길면 글자를 줄이고, 그래도 길면 뒤를 잘라 …로 끝낸다. 글꼴이 없으면 Hershey(한글은 ?)."""
    ff = _ufont()
    x, y = int(org[0]), int(org[1])

    def width(t: str, sz: int) -> int:
        """그렸을 때의 폭. FontFace용 getTextSize는 사각형 (x, y, w, h)를 돌려준다."""
        if ff is None:
            return cv2.getTextSize(t, FONT, sz / 30, 2)[0][0]
        return cv2.getTextSize((img.shape[1], img.shape[0]), t, (0, 0), ff, sz)[2]

    if max_w:
        while size > 14 and width(s, size) > max_w:  # 14 px보다 작으면 읽기 어렵다
            size -= 2
        while len(s) > 1 and width(s, size) > max_w:
            # Hershey 글꼴에는 …가 없다(?로 그려진다)
            s = s[:-2] + ("…" if ff is not None else ".")
    if ff is None:
        text(img, s, (x, y), size / 30, color, 2)
    else:
        cv2.putText(img, s, (x, y), color, ff, size)


def sample_color(det: Detection | None, i: int, default=WHITE):
    """초록 = 보임, 빨강 = 가려짐, 회색 = 계속 가려져 판정에서 잠시 뺀 샘플."""
    if det is None:
        return default
    if det.visible[i]:
        return GREEN
    return GRAY if det.masked is not None and det.masked[i] else RED


def draw_layout(img, layout: SampleLayout, det: Detection | None = None, scale: float = 1.0,
                outline: bool = True) -> None:
    """샘플점(상태별 색)을 영상 위에 그린다. scale은 화면 표시 배율, outline은 선 윤곽(노랑)을 함께 그릴지."""
    if outline:
        pts = np.rint(layout.outline * scale).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], layout.closed, YELLOW, 1, cv2.LINE_AA)
    r = max(2, int(round(3 * scale)))
    centers = [(int(round(x)), int(round(y))) for x, y in layout.centers * scale]
    for c in centers:  # 어두운 테두리를 먼저 깔아 어떤 바닥에서도 점이 보이게 한다
        cv2.circle(img, c, r + 1, (20, 20, 20), -1, cv2.LINE_AA)
    for i, c in enumerate(centers):
        cv2.circle(img, c, r, sample_color(det, i), -1, cv2.LINE_AA)


def status_bar(det: Detection | None, n: int, width: int, height: int = 14) -> np.ndarray:
    """샘플점 상태를 순서대로 칸에 칠한 가로 막대. 영상 위 점이 작아도 어디가 가려졌는지 보인다."""
    bar = np.full((height, width, 3), BAR_BG, np.uint8)
    for i in range(n):
        x0, x1 = int(i * width / n), int((i + 1) * width / n)
        bar[1:-1, x0 + 1:max(x0 + 2, x1 - 1)] = sample_color(det, i, GRAY)  # 칸이 좁아도 1 px은 칠한다
    return bar


STATUS_BAR_H = 14


def strip_panel_height(layout: SampleLayout, width: int) -> int:
    """strip_panel이 차지할 높이. 창 크기를 정할 때 그리기 전에 미리 알아야 한다."""
    return strip_height(layout, width) + STATUS_BAR_H


def strip_panel(img, layout: SampleLayout, det: Detection | None, width: int) -> np.ndarray:
    """테이프를 편 버드아이뷰(quad 모드) + 샘플점 상태 막대."""
    parts = []
    sv = strip_view(img, layout, width)
    if sv is not None:
        parts.append(sv)
    parts.append(status_bar(det, layout.n, width, STATUS_BAR_H))
    return np.vstack(parts)


def magnifier(img, x: int, y: int, r: int = 16, zoom: int = 6) -> np.ndarray:
    """(x, y) 주변을 확대하고 십자선을 그린 돋보기. 보정 화면에서 가는 테이프에 점을 픽셀 단위로 찍을 때 쓴다."""
    h, w = img.shape[:2]
    # 가장자리에서도 크기가 같게 r만큼 덧댄다. 덧댄 뒤 점은 (x + r, y + r)이므로 x:x + 2r + 1이 점을 가운데에 둔다
    pad = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    patch = pad[y:y + 2 * r + 1, x:x + 2 * r + 1]
    # 픽셀 경계가 그대로 보이게 보간하지 않는다
    big = cv2.resize(patch, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
    c = r * zoom + zoom // 2
    cv2.line(big, (c, 0), (c, big.shape[0]), YELLOW, 1)
    cv2.line(big, (0, c), (big.shape[1], c), YELLOW, 1)
    cv2.rectangle(big, (0, 0), (big.shape[1] - 1, big.shape[0] - 1), WHITE, 1)
    return big


def paste(dst, src, x: int, y: int) -> None:
    """src를 dst의 (x, y)에 붙인다. 넘치면 잘리지 않게 안쪽으로 밀어 넣는다."""
    h, w = src.shape[:2]
    H, W = dst.shape[:2]
    x, y = max(0, min(x, W - w)), max(0, min(y, H - h))
    dst[y:y + h, x:x + w] = src


CLOCK_DATE = GRAY              # 날짜
CLOCK_HM = WHITE               # 시:분
CLOCK_SEC = LIGHT              # 초
CLOCK_ZONE = GRAY              # KST


def _segments_size(segs, scale: float, thick: int) -> tuple[int, int]:
    """구간들([(글자, 색), ...])을 한 줄로 이었을 때의 (전체 폭, 최대 높이)."""
    sizes = [cv2.getTextSize(s, FONT, scale, thick)[0] for s, _ in segs]
    return sum(w for w, _ in sizes), max(h for _, h in sizes)


def _draw_segments(img, segs, x: int, y: int, scale: float, thick: int) -> None:
    """한 줄을 구간별 색으로 이어 그린다."""
    for s, color in segs:
        label(img, s, (x, y), scale, color, thick)
        x += text_width(s, scale, thick)


KEYS_LINE_H = 22


def _text_block(width: int, height: int, layouts) -> np.ndarray:
    """layouts(줄 목록 후보: [(구간들, 상대 크기), ...]) 가운데 마지막 줄 글자가 가장 크게 나오는 배치를
    골라 가운데에 그린 이미지. 낮은 칸에서는 한 줄, 높은 칸에서는 두 줄 배치가 뽑힌다."""
    img = np.full((height, width, 3), BAR_BG, np.uint8)
    best = None
    for lines in layouts:
        sizes = [_segments_size(segs, w, 2) for segs, w in lines]
        # s는 전체 기준 배율. 16·8은 좌우·상하 여백, 1.5는 줄 간격 여유
        s = min((width - 16) / max(w for w, _ in sizes), (height - 8) / (sum(h for _, h in sizes) * 1.5))
        if best is None or s * lines[-1][1] > best[0]:
            best = (s * lines[-1][1], s, lines)
    _, s, lines = best
    # OpenCV 5 글꼴은 획이 굵을수록 글자 폭·높이도 커지므로, 실제 굵기로 다시 재서 넘치면 줄인다
    for _ in range(4):
        rows = []
        for segs, w in lines:
            thick = max(1, int(round(s * w * 1.4)))
            tw, th = _segments_size(segs, s * w, thick)
            rows.append((segs, s * w, thick, tw, th))
        over = max(max(r[3] for r in rows) / (width - 16),
                   (sum(r[4] for r in rows) * 1.4) / (height - 8))
        if over <= 1.0:
            break
        s /= over * 1.02
    gap = rows[-1][4] * 0.4
    y = (height - sum(r[4] for r in rows) - gap * (len(rows) - 1)) / 2
    for segs, sc, thick, tw, th in rows:
        y += th
        _draw_segments(img, segs, (width - tw) // 2, int(y), sc, thick)
        y += gap
    return img


def clock_block(width: int, height: int, epoch: float) -> np.ndarray:
    """서울 시간: 날짜(하늘색)·시:분(흰색)·초(노란색)·KST(회색)."""
    t = kst(epoch)
    date, hm, sec = f"{t:%Y-%m-%d}", f"{t:%H:%M}", f"{t:%S}"
    return _text_block(width, height, [
        [([(date + " ", CLOCK_DATE), (hm, CLOCK_HM), (":" + sec, CLOCK_SEC), (" KST", CLOCK_ZONE)], 1.0)],
        [([(date, CLOCK_DATE), ("  KST (Seoul)", CLOCK_ZONE)], 0.38), ([(hm, CLOCK_HM), (":" + sec, CLOCK_SEC)], 1.0)],
    ])


# 예선 타이머 상태 → (버튼 글자, 색). confirm은 진행 중 한 번 누른 뒤의 확인 대기
QUAL_BUTTON = {"ready": ("START", PILL_ARMED), "confirm": ("CONFIRM STOP?", NOTE_ERROR),
               "running": ("STOP", PILL_LOCKOUT), "finished": ("RESET", (150, 100, 50))}
# 세션 기록: 대기(저장 안 함) → REC START → 기록 중 → REC STOP 두 번(확인) → 대기
# preview는 재생 판정의 대기: 판정·랩은 보여 주지만 저장하지 않는다
REC_BUTTON = {"standby": ("REC START", PILL_ARMED), "preview": ("REC START", PILL_ARMED),
              "recording": ("REC STOP", NOTE_ERROR), "confirm": ("CONFIRM STOP?", PILL_LOCKOUT)}


def button(img, rect: tuple[int, int, int, int], caption: str, fill) -> None:
    """둥근 버튼. 글자는 버튼에 맞춰 크기를 정한다."""
    x0, y0, x1, y1 = rect
    rounded(img, rect, fill, radius=8)
    # 배율 1.0으로 재서 크기를 정한 뒤, 굵기에 따라 글자 폭이 달라지므로 실제 굵기로 다시 잰다
    (lw, lh), _ = cv2.getTextSize(caption, FONT, 1.0, 2)
    s = min((x1 - x0 - 16) / lw, (y1 - y0 - 10) / lh / 1.3, 0.8)
    th = max(1, int(round(s * 2)))
    (lw, lh), _ = cv2.getTextSize(caption, FONT, s, th)
    label(img, caption, (x0 + (x1 - x0 - lw) // 2, y0 + (y1 - y0 + lh) // 2), s, WHITE, th)


def qualifying_block(width: int, height: int, state: str, remaining: float, confirming: bool,
                     with_button: bool = True) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """예선 타이머(남은 시간)와 버튼. (이미지, 버튼 사각형 x0,y0,x1,y1). with_button=False(관람용)면 시간만."""
    img = np.full((height, width, 3), BAR_BG, np.uint8)
    rect = None
    bx = width + 6  # 버튼이 없으면 아래의 bx - 6이 전체 폭이 되어 시간이 칸을 다 쓴다
    if with_button:
        bw, bh = int(np.clip(width * 0.3, 70, 220)), int(np.clip(height * 0.62, 22, 80))
        bx, by = width - bw - 10, (height - bh) // 2
        rect = (bx, by, bx + bw, by + bh)
        button(img, rect, *QUAL_BUTTON["confirm" if confirming else state])

    secs = int(np.ceil(remaining - 1e-9))  # 카운트다운은 올림: 시작 직후 6:00, 끝나는 순간 0:00
    mmss = f"{secs // 60}:{secs % 60:02d}"
    if state == "finished":
        color, status = RED, "TIME UP"
    elif state == "running":
        color, status = (RED if remaining <= 10 else YELLOW if remaining <= 60 else GREEN), "RUNNING"
    else:
        color, status = WHITE, "READY"
    block = _text_block(bx - 6, height, [
        [([("QUALIFYING ", CLOCK_ZONE), (mmss, color)], 1.0)],
        [([("QUALIFYING  ", CLOCK_ZONE), (status, color)], 0.38), ([(mmss, color)], 1.0)],
    ])
    img[:, :bx - 6] = block
    return img, rect


def bottom_area(width: int, height: int, epoch: float, keys: tuple[str, str] | None,
                qualifying: tuple[str, float, bool], with_button: bool = True
                ) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """하단: 맨 위 키 안내 한 줄, 아래를 반으로 나눠 왼쪽은 서울 시간, 오른쪽은 예선 타이머와 버튼.

    창을 키우면(최대화·전체화면) 남는 높이만큼 두 칸의 글자가 커진다. (이미지, 버튼 사각형)을 돌려준다.
    관람용 화면은 keys=None, with_button=False로 키 안내와 버튼을 빼고 시간만 크게 보여 준다.
    """
    bar = np.full((height, width, 3), BAR_BG, np.uint8)
    top, half = 0, width // 2
    if keys:
        # keys는 (긴 안내, 짧은 안내). 폭에 들어가는 첫 번째를 쓴다
        k = next((k for k in keys if text_width(k, 0.42) <= width - 16), keys[-1])
        label(bar, k, (8, 16), 0.42, GRAY)
        top = KEYS_LINE_H
    bar[top:, :half] = clock_block(half, height - top, epoch)
    q, rect = qualifying_block(width - half, height - top, *qualifying, with_button=with_button)
    bar[top:, half:] = q
    cv2.line(bar, (half, top + 4), (half, height - 4), LINE_COLOR, 1)
    # 버튼 사각형은 클릭 판정에 쓰이므로 칸 안 좌표를 bar 전체 좌표로 바꿔 돌려준다
    return bar, (half + rect[0], top + rect[1], half + rect[2], top + rect[3]) if rect else None


def banners(img, items: list[tuple[str, tuple]]) -> None:
    """영상 왼쪽 위에 경고·알림을 글자 폭에 맞춘 띠로 쌓는다. 폭이 모자라면 글자를 줄인다."""
    y = 8
    pad, h, thick = 12, 32, 2
    for s, color in items:
        scale = min(0.7, 0.7 * (img.shape[1] - 16 - 2 * pad) / text_width(s, 0.7, thick))
        (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
        cv2.rectangle(img, (8, y), (8 + tw + 2 * pad, y + h), color, -1)
        label(img, s, (8 + pad, y + (h + th) // 2), scale, WHITE, thick)
        y += h + 6


def state_bar_height(width: int) -> int:
    """상태 줄 높이. 창이 넓으면 글자도 함께 커지도록 폭에 맞춘다."""
    return int(np.clip(width * 0.05, 48, 84))


def state_badge(timer: LapTimer, t: float, rec: str | None = None) -> tuple[str, tuple]:
    """판정 상태 알약의 (글자, 색). CONFIRM은 ARMED에서 가려짐 프레임을 세는 중이라는 뜻이다."""
    if rec == "standby":
        return "STANDBY", PILL_IDLE
    if timer.state == State.LOCKOUT:
        return f"LOCKOUT {timer.lockout_left(t):.1f}s", PILL_LOCKOUT
    if timer.state == State.ARMED:
        n = timer.confirm_count()
        return (f"CONFIRM {n}/{timer.decision.confirm_frames}", PILL_CONFIRM) if n else ("ARMED", PILL_ARMED)
    return "IDLE", PILL_IDLE


def state_bar(width: int, timer: LapTimer, det: Detection | None, t: float, rec: str | None = None,
              public: bool = False) -> np.ndarray:
    """영상 아래 상태 줄: 판정 상태 알약, 가려진 점의 수와 연속 구간, 지금 달리는 랩의 경과 시간.
    public(관람용)이면 가려진 점의 수와 연속 구간은 뺀다."""
    h = state_bar_height(width)
    k = h / 64  # 높이 64 px일 때의 값을 기준으로 함께 줄이고 키운다
    bar = np.full((h, width, 3), BAR_BG, np.uint8)
    s, fill = state_badge(timer, t, rec)
    scale, thick = 0.72 * k, max(1, round(2 * k))
    (tw, th), _ = cv2.getTextSize(s, FONT, scale, thick)
    pad, ph = int(16 * k), int(40 * k)
    x0, y0 = int(12 * k), (h - ph) // 2
    rounded(bar, (x0, y0, x0 + tw + 2 * pad, y0 + ph), fill)
    label(bar, s, (x0 + pad, y0 + (ph + th) // 2), scale, WHITE, thick)
    x = x0 + tw + 2 * pad + int(14 * k)

    # 시간 자리는 가장 넓은 값으로 고정해, 숫자가 바뀌어도 LAP 글자가 흔들리지 않게 한다
    num_scale, num_thick = 1.2 * k, max(2, round(3 * k))
    edge = width - int(14 * k)
    num_w = text_width("00.000", num_scale, num_thick)
    valid = timer.valid_crossings()
    if rec != "standby" and valid:
        run = format_time(max(0.0, t - valid[-1].t))
        run_w = text_width(run, num_scale, num_thick)
        num_h = cv2.getTextSize(run, FONT, num_scale, num_thick)[0][1]
        base = (h + num_h) // 2
        label(bar, run, (edge - run_w, base), num_scale, WHITE, num_thick)
        lap = f"LAP {len(timer.laps()) + 1}"
        label(bar, lap, (edge - max(num_w, run_w) - int(14 * k) - text_width(lap, 0.6 * k, thick), base),
              0.6 * k, GRAY, thick)
    # 창이 좁으면 시간과 겹치지 않게 뺀다
    if det is not None and not public and x + 130 * k < edge - num_w - 110 * k:
        n = len(det.visible)
        hidden = int(round(det.occluded_ratio * n))  # 판정에서 잠시 뺀 샘플은 세지 않는다
        label(bar, f"hidden {hidden}/{n}", (x, h // 2 - int(3 * k)), 0.5 * k, LIGHT)
        label(bar, f"run {det.max_run}", (x, h // 2 + int(18 * k)), 0.5 * k, LIGHT)
    return bar


LAP_ROW_H = 26


def _tile(img, rect: tuple[int, int, int, int], caption: str, value: str, color) -> None:
    """LAST·BEST 칸: 위에 작은 설명, 아래에 큰 시간. 시간이 칸보다 길면 글자를 줄인다."""
    x0, y0, x1, y1 = rect
    rounded(img, rect, CARD_BG, radius=8)
    label(img, caption, (x0 + 12, y0 + 22), 0.45, GRAY)
    scale = min(1.05, 1.05 * (x1 - x0 - 24) / text_width(value, 1.05, 2))
    label(img, value, (x0 + 12, y1 - 14), scale, color, 2)


def lap_panel(timer: LapTimer, height: int, width: int, now_t: float | None,
              info: list[tuple[str, tuple]], scroll: int = 0, wheel_hint: bool = True,
              rec: str | None = None, with_button: bool = True, team: tuple[str, tuple] | None = None
              ) -> tuple[np.ndarray, int, tuple[int, int, int, int] | None]:
    """오른쪽 랩 패널. 랩 목록은 최신이 위이고, scroll(최신에서 몇 줄 내려왔는지)만큼 예전 기록을 보여 준다.

    rec는 세션 기록 상태(REC_BUTTON의 키). 주면 제목 아래에 REC 버튼을 그린다(with_button=False인 관람용은 빼고).
    team(글자, 색)을 주면 제목 자리에 팀 이름을 쓴다(한글 가능).
    (패널, 실제 적용된 scroll, REC 버튼 사각형)을 돌려준다. scroll은 목록 길이에 맞춰 잘린다.
    """
    p = np.full((height, width, 3), PANEL_BG, np.uint8)
    cv2.line(p, (0, 0), (0, height - 1), LINE_COLOR, 1)
    y = 30  # y는 위에서부터 내려가는 글자 기준선
    if team:
        utext(p, team[0], (14, y + 2), 24, team[1], max_w=width - 28)
    else:
        label(p, "ROBORACER LAP TIMER", (14, y), 0.65, WHITE, 2)
    rect = None
    if rec is not None and with_button:
        rect = (14, y + 12, width - 14, y + 52)
        button(p, rect, *REC_BUTTON[rec])
        y += 50

    laps = timer.laps()
    best = best_of(laps)  # laps 안의 객체라 아래에서 is로 견줄 수 있다
    last = laps[-1] if laps else None
    top = y + 14
    gap = 8
    tile_w = (width - 28 - gap) // 2
    _tile(p, (14, top, 14 + tile_w, top + 76), f"LAST  L{last.n}" if last else "LAST",
          format_time(last.time) if last else "-", WHITE)
    _tile(p, (14 + tile_w + gap, top, width - 14, top + 76), f"BEST  L{best.n}" if best else "BEST",
          format_time(best.time) if best else "-", GREEN)
    y = top + 76 + 24

    valid = timer.valid_crossings()
    summary = f"LAPS {len(laps)}   CROSSINGS {len(valid)}"
    if valid and now_t is not None:
        summary += f"   ELAPSED {format_time(max(0.0, now_t - valid[0].t))}"
    label(p, summary, (14, y), 0.45, LIGHT)
    if with_button and rec in ("standby", "preview"):
        label(p, "not saving", (width - text_width("not saving", 0.45) - 14, y), 0.45, ORANGE)
    y += 10
    cv2.line(p, (14, y), (width - 14, y), LINE_COLOR, 1)

    # 아래쪽 info 줄 자리를 뺀 높이에 랩이 몇 줄 들어가는지 센다(first_y가 첫 줄 기준선이라 +1)
    # 목록 위 16 px은 목록이 넘칠 때의 위치 표시 자리다
    rows_bottom = height - 22 * len(info) - 14
    first_y = y + 16 + LAP_ROW_H - 4
    fit = max(1, (rows_bottom - 6 - first_y) // LAP_ROW_H + 1)
    desc = laps[::-1]
    scroll = int(np.clip(scroll, 0, max(0, len(desc) - fit)))
    y = first_y
    for lap in desc[scroll:scroll + fit]:
        # 최고 랩은 줄 전체를 칠한다. S 정지 출발 랩(최고 랩 제외), T 예선 시간 종료 후에 끝난 랩
        is_best = best is lap
        if is_best:
            rounded(p, (12, y - 19, width - 24, y + 6), BEST_ROW_BG, radius=6)
        color = GREEN if is_best else (GRAY if not lap.counted else ORANGE if lap.after_time_up else WHITE)
        label(p, f"L{lap.n}", (22, y), 0.58, color if is_best else GRAY)
        mark = ("BEST" if is_best else ("S" if not lap.counted else "")) + (" T" if lap.after_time_up else "")
        label(p, mark.strip(), (78, y), 0.45, ORANGE if lap.after_time_up else color)
        s = format_time(lap.time)
        label(p, s, (width - 34 - text_width(s, 0.62, 1), y), 0.62, color, 2 if is_best else 1)
        y += LAP_ROW_H
    if len(desc) > fit:
        # 목록이 넘치면 위치(최신부터 몇 번째~몇 번째 / 전체)와 스크롤 막대를 보여 준다.
        # 최신 위치가 아니면 노란색으로 표시해 새 랩이 위에 있다는 것을 알린다
        s = f"{scroll + 1}-{min(scroll + fit, len(desc))} / {len(desc)}" + ("  wheel" if wheel_hint else "")
        label(p, s, (width - text_width(s, 0.4) - 24, first_y - LAP_ROW_H + 8), 0.4, YELLOW if scroll else GRAY)
        bar_top, bar_bottom = first_y - 16, first_y + (fit - 1) * LAP_ROW_H + 6
        cv2.line(p, (width - 10, bar_top), (width - 10, bar_bottom), LINE_COLOR, 3)
        th = max(12, int((bar_bottom - bar_top) * fit / len(desc)))
        ty = bar_top + int((bar_bottom - bar_top - th) * scroll / max(1, len(desc) - fit))
        cv2.line(p, (width - 10, ty), (width - 10, ty + th), YELLOW if scroll else GRAY, 3)

    y = rows_bottom
    if info:
        cv2.line(p, (14, y - 2), (width - 14, y - 2), LINE_COLOR, 1)
    y += 16
    for s, color in info:
        label(p, s, (14, y), 0.44, color)
        y += 22
    return p, scroll, rect

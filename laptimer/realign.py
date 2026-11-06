"""계측을 멈추지 않고 출발선을 다시 맞춘다.

충돌로 카메라가 밀리면 샘플점이 테이프 밖에 놓여 선이 계속 '가려짐'으로 보인다. 그때 계측 창에서 r을 누르면
최근 프레임 중앙값을 새 기준 영상으로 잡고, 이전 기준 영상 대비 이동량(위상 상관)만큼 점을 옮긴 뒤
테이프 중심에 다시 맞춘다. 자동으로 안 맞으면 e로 점을 테이프 근처에 대충 옮기면, 그 근처에서 테이프를 찾아
(geometry.find_tape) 같은 방식으로 적용한다.
색·차분 임계값은 그대로 둔다(빈 트랙이 아닐 수 있는 계측 중에 다시 재면 임계값이 흐트러진다).

realign()의 순서(r 키의 경우)
  1. 최근 프레임의 중앙값을 새 기준 영상으로 삼는다. 지나가던 차와 사람은 중앙값에서 빠진다.
  2. 선 주변을 두 가지 넓이로 위상 상관해 이동량 후보를 얻고, 후보마다 점을 옮겨 테이프에 붙여 본다.
  3. 테이프 위로 보이는 샘플 비율이 가장 높은 후보를 고른다.
  4. 모으는 동안 카메라가 아직 움직였거나 테이프 위 비율이 MIN_ON_TAPE보다 낮으면 AlignError로 거절한다.

realign()은 계산만 하고 계측 상태를 바꾸지 않으므로 별도 스레드에서 돌려도 된다. 그동안 계측은 지금 선으로 이어지고,
성공했을 때만 호출한 쪽이 프레임 사이에 결과를 끼운다. 거절되면 지금 쓰던 선이 그대로 남는다.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

import cv2
import numpy as np

from .config import Config, LineConfig
from .detector import LineDetector
from .geometry import SampleLayout, ShiftMonitor, build_layout, find_tape, snap_to_tape

SHIFT_MARGINS = (40, 120)  # 이동량을 잴 선 주변 여유(px). 좁으면 주변 사람·차에 덜 흔들리고, 넓으면 크게 밀려도
                           # 잡는다. 둘 다 재서 테이프에 더 잘 맞는 쪽을 쓴다(120은 근처에서 사람이 움직이면 틀리기 쉽다)
MOVED_PX = 1.0         # 이보다 적게 밀렸으면 점은 그대로 두고 기준 영상만 새로 잡는다
MIN_RESPONSE = 0.2     # 위상 상관 신뢰도가 이보다 낮으면 이동량을 믿지 않는다
STABLE_PX = 1.5        # 모은 프레임의 앞·뒤 이동량이 이만큼 넘게 다르면 카메라가 아직 움직이는 중
MIN_ON_TAPE = 0.95     # 새 위치에서 테이프로 보이는 샘플이 이 비율 이상이어야 적용
CONTRAST_KEEP = 0.5    # 샘플의 테이프-바닥 대비가 보정 때(중앙값)의 이 비율 이상이면 테이프 위로 본다
MANUAL_SNAP_PX = 3.0   # 손으로 옮긴 점은 이 안에서만 테이프 중심으로 붙인다(옆의 덕트·배수구 경계로 끌려가지 않게)


class AlignError(Exception):
    """맞추지 못한 이유(계측 창·로그에 그대로 보여 준다). en은 화면(영문)용."""

    def __init__(self, ko: str, en: str):
        super().__init__(ko)
        self.en = en


@dataclass
class Alignment:
    """다시 맞추기 결과. 호출한 쪽이 이 값으로 판정기를 바꿔 끼운다."""

    points: list[list[float]]  # 새 선 좌표
    layout: SampleLayout       # 새 좌표의 샘플 배치
    reference: np.ndarray      # 새 기준 영상(모은 프레임의 중앙값)
    moved: bool                # 점 위치가 바뀌었는지(아니면 기준 영상만 새로 잡음)
    dx: float = 0.0            # 잰 카메라 이동량(px). 손으로 옮겼으면 0
    dy: float = 0.0
    on_tape: float = 1.0       # 새 위치에서 테이프 색으로 보이는 샘플 비율


def realign(cfg: Config, points, base: np.ndarray, frames: list[np.ndarray],
            manual: list[list[float]] | None = None) -> Alignment:
    """frames(최근 프레임들)의 중앙값으로 선을 다시 맞춘다. 실패하면 AlignError.

    points·base는 지금 쓰는 선 좌표와 그 좌표를 찍은 기준 영상. manual을 주면 이동량을 재지 않고
    그 점들(계측 창에서 손으로 옮긴 위치)을 테이프에 맞춰 쓴다.
    """
    ref = median(frames)
    h, w = ref.shape[:2]
    line = cfg.line
    old_layout = build_layout(line_with(line, points), (w, h))
    # 보정 때의 테이프-바닥 대비를 기준으로 삼는다. 대비가 10 미만이거나 side 점이 없으면 이 검사를 하지 않는다
    base_c = tape_contrast(base, old_layout)
    keep = CONTRAST_KEEP * float(np.median(base_c)) if base_c is not None and np.median(base_c) >= 10 else None

    def place(pts: list, radius: float | None) -> tuple[list, SampleLayout, float]:
        """점을 radius 안에서 테이프 중심에 붙이고(None이면 그대로) 배치를 만든 뒤, 테이프 위로 보이는 샘플 비율을 잰다."""
        pts = [list(map(float, p)) for p in pts]
        if radius is not None and line.mode == "polyline":
            pts = snap_to_tape(ref, pts, radius=radius)
        arr = np.asarray(pts)
        if (arr < 0).any() or (arr[:, 0] >= w).any() or (arr[:, 1] >= h).any():
            raise AlignError("옮긴 선이 화면 밖으로 나갑니다. 카메라를 되돌리거나 ② 보정을 다시 하세요",
                             "line would leave the image - move the camera back or recalibrate")
        try:
            lay = build_layout(line_with(line, pts), (w, h))
        except (ValueError, np.linalg.LinAlgError) as e:
            raise AlignError(f"선 좌표가 올바르지 않습니다: {e}", "invalid line points") from e
        # 테이프 위인지: 색 범위만으로는 모자란다(검은 테이프는 '밝기 195 이하'라 회색 바닥도 통과).
        # 그래서 테이프와 양옆 바닥의 대비가 보정 때만큼 나오는지도 본다(테이프 색과 상관없이 쓸 수 있음)
        # 판정기에서는 color_ok만 쓴다. ref를 ref와 비교하므로 차분은 의미가 없다
        ok = LineDetector(lay, cfg.color, cfg.diff, cfg.decision, ref).process(ref).color_ok \
            if cfg.color.enabled else np.ones(lay.n, bool)
        if keep is not None:
            ok = ok & (tape_contrast(ref, lay) >= keep)
        return pts, lay, float(ok.mean())

    dx = dy = 0.0
    if manual is not None:
        # 대충 옮긴 양 끝 근처(±25 px)에서 테이프를 찾고, 못 찾으면 옮긴 자리에서 3 px 안으로만 붙인다
        moved = True
        tries = []
        if line.mode == "polyline":
            try:
                # find_tape가 이미 중심을 맞췄으므로 다시 붙이지 않는다
                tries.append(place(find_tape(ref, manual[0], manual[-1]), None))
            except (ValueError, AlignError):   # 못 찾았거나 찾은 선이 화면 밖이면 아래 대안으로
                pass
        try:
            tries.append(place(manual, MANUAL_SNAP_PX))
        except AlignError:                     # 놓은 자리가 화면 밖이어도 찾은 선이 있으면 그것을 쓴다
            if not tries:
                raise
        pts, layout, on_tape = max(tries, key=lambda r: r[2])   # 둘 다 되면 테이프 위 샘플이 많은 쪽
    else:
        # 여유를 달리해 잰 이동량 후보마다 선을 놓아 보고, 테이프에 가장 잘 맞는 것을 쓴다
        cands = []
        for margin in SHIFT_MARGINS:
            mon = ShiftMonitor(base, old_layout, margin=margin)
            cdx, cdy, resp = mon.measure(ref)
            if resp >= MIN_RESPONSE:
                cands.append((mon, cdx, cdy))
        if not cands:
            raise AlignError("장면이 많이 바뀌어 카메라 이동량을 잴 수 없습니다. e 키로 선을 직접 옮기세요",
                             "cannot measure camera shift - press e and drag the line")
        best = None
        for mon, cdx, cdy in cands:
            m = bool(np.hypot(cdx, cdy) >= MOVED_PX)
            # 이동량이 조금 틀려도 테이프를 찾도록, 옮긴 자리에서 6 px 안의 테이프 중심에 붙인다
            try:  # 거의 안 밀렸으면 점은 그대로(기준 영상만 새로)
                placed = place([[p[0] + cdx, p[1] + cdy] for p in points], 6.0) if m else place(points, None)
            except AlignError:
                continue
            # 동점이면 먼저 잰 좁은 여유를 유지한다(주변 사람과 차에 덜 흔들린다)
            if best is None or placed[2] > best[1][2]:
                best = ((mon, cdx, cdy, m), placed)
        if best is None:
            raise AlignError("옮긴 선이 화면 밖으로 나갑니다. 카메라를 되돌리거나 ② 보정을 다시 하세요",
                             "line would leave the image - move the camera back or recalibrate")
        (mon, dx, dy, moved), (pts, layout, on_tape) = best
        # 모은 프레임의 앞·뒤 1/5씩을 비교한다. 삼각대가 아직 흔들리는 중이면 중앙값도 이동량도 믿을 수 없다
        k = max(1, len(frames) // 5)
        (ax, ay, _), (bx, by, _) = mon.measure(median(frames[:k])), mon.measure(median(frames[-k:]))
        if np.hypot(ax - bx, ay - by) > STABLE_PX:
            raise AlignError(f"카메라가 아직 움직이고 있습니다(모으는 동안 {np.hypot(ax - bx, ay - by):.1f} px 변함). "
                             "삼각대를 고정한 뒤 다시 r",
                             "camera still moving - fix the tripod, then press r again")
    # 마지막 관문이다. 여기서 거절하면 지금 쓰던 선이 그대로 남는다
    if on_tape < MIN_ON_TAPE:
        hint = ("점을 테이프 위에 더 정확히 놓고(창을 키우거나 f 전체화면) 다시 ENTER" if manual is not None else
                "선 위의 차·사람이 비킨 뒤 다시 r, 그래도 안 되면 e로 선을 직접 옮기세요")
        raise AlignError(f"새 위치의 샘플 {100 * (1 - on_tape):.0f}%가 테이프 위가 아닙니다"
                         f"(이동 dx {dx:+.1f}, dy {dy:+.1f} px). {hint}",
                         f"{100 * (1 - on_tape):.0f}% of samples off the tape - "
                         + ("place the points on the tape more exactly" if manual is not None else
                            "clear the line and press r again, or press e"))
    return Alignment(pts, layout, ref, moved, dx, dy, on_tape)


def median(frames: list[np.ndarray]) -> np.ndarray:
    """프레임들의 픽셀별 중앙값 영상. 움직이는 물체가 빠져 빈 트랙에 가까워진다."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def tape_contrast(img: np.ndarray, layout: SampleLayout) -> np.ndarray | None:
    """샘플점별 테이프(core)와 양옆 바닥(side)의 색 차이(BGR 거리). side 점이 없는 배치면 None."""
    if layout.xs.shape[1] <= layout.n_core:
        return None
    px = img[layout.ys, layout.xs].astype(np.float32)
    return np.linalg.norm(px[:, :layout.n_core].mean(axis=1) - px[:, layout.n_core:].mean(axis=1), axis=1)


def line_with(line: LineConfig, points) -> LineConfig:
    """점만 바꾼 LineConfig 사본. 후보를 시험하는 동안 원래 설정을 건드리지 않기 위함이다."""
    return dataclasses.replace(line, points=[list(map(float, p)) for p in points])


def draw_handles(img: np.ndarray, points, scale: float, ox: int = 0) -> None:
    """선 직접 옮기기(e) 중인 점과 선을 계측 창 영상 위에 그린다. scale은 영상→창 배율, ox는 영상의 x 시작 위치."""
    p = (np.asarray(points, dtype=np.float64) * scale + [ox, 0]).round().astype(np.int32)
    cv2.polylines(img, [p.reshape(-1, 1, 2)], False, (255, 255, 0), 1, cv2.LINE_AA)
    for i, (x, y) in enumerate(p):
        cv2.circle(img, (int(x), int(y)), 9, (255, 255, 0), 2, cv2.LINE_AA)
        cv2.putText(img, str(i + 1), (int(x) + 10, int(y) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2,
                    cv2.LINE_AA)

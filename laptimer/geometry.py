"""출발선 위 판정용 샘플점 배치.

quad 모드: 테이프 띠의 네 모서리를 호모그래피로 직사각형(버드아이뷰)에 대응시키고,
그 직사각형 안에서 길이 방향으로 균일한 간격(= 바닥 위 실제 거리 기준 균일)으로 샘플점을 놓는다.
polyline 모드: 영상에서 선의 중심에 찍은 점들(보정 화면에서는 양 끝과 가운데 세 점)을 잇고,
             영상 위 길이 기준으로 균일하게 놓는다. (화면에서 폭이 몇 px뿐인 가는 테이프에 적합)

샘플점 하나는 테이프 위의 작은 격자(core)와, 테이프 양옆 바닥의 점(side)으로 이루어진다.
core는 색 판정과 차분 판정에, side는 차분 판정에만 쓴다.

샘플 좌표를 미리 계산해 두면 프레임마다 numpy 인덱싱 한 번으로 픽셀을 읽을 수 있어, 높은 fps에서도 판정이 밀리지 않는다.

배치 말고 가는 테이프를 다루는 도구도 여기 있다.
  find_tape     대충 그은 선분 근처에서 테이프를 찾는다(먼 거리, 직선 맞춤).
  snap_to_tape  이미 테이프 근처에 있는 점을 테이프 중심으로 옮긴다(가까운 거리, 점마다 미세 조정).
  ShiftMonitor  기준 영상과 비교해 카메라가 얼마나 밀렸는지 잰다.
좌표는 모두 영상 픽셀 (x, y)이고 y는 아래쪽이 +다. 프로파일 계산에서 t는 선에 직각인 방향의 위치(px)다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import LineConfig

# 샘플 한 점을 이루는 작은 격자(3×3). 길이 방향으로는 이웃 샘플과 겹치지 않게, 폭 방향으로는 경계가 번진
# 테이프 가장자리를 피해 안쪽만 읽는다
_ALONG = (-0.25, 0.0, 0.25)       # 샘플 간격 대비
_ACROSS = (0.3, 0.5, 0.7)         # 테이프 폭 대비 (quad)


@dataclass
class SampleLayout:
    """미리 계산한 샘플 좌표. N은 샘플점 수, P는 샘플점 하나의 픽셀 수(core + side)."""

    xs: np.ndarray                 # (N, P) int32 — 샘플점별 픽셀 좌표. 앞의 n_core개가 테이프 위
    ys: np.ndarray                 # xs와 같은 모양
    n_core: int                    # P 중 테이프 위 픽셀 수. 나머지는 side
    centers: np.ndarray            # (N, 2) float32
    outline: np.ndarray            # 그리기용 다각형/폴리라인 (K, 2)
    closed: bool                   # outline이 닫힌 다각형인지
    to_strip: np.ndarray | None    # 3x3, 영상 → 직사각형(길이 L × 폭 W) (quad 모드)
    strip_size: tuple[float, float] | None  # (L, W)

    @property
    def n(self) -> int:
        return len(self.centers)


def order_quad(points) -> np.ndarray:
    """테두리를 따라 찍은 네 점을 [끝A-1, 끝A-2, 끝B-2, 끝B-1] 순서로 정리한다.

    p0-p1, p2-p3가 테이프의 짧은 변(양 끝), p1-p2, p3-p0이 긴 변이 되게 하고,
    끝 A가 영상에서 왼쪽(선이 세로에 가까우면 위쪽)에 오도록 한다.
    또 띠 뷰가 거울상이 되지 않도록 폭 방향(p0→p1)이 길이 방향의 시계 방향 쪽이 되게 맞춘다.
    """
    p = np.asarray(points, dtype=np.float64).reshape(4, 2)
    # 마주 보는 변 길이의 합으로 짧은 변을 가려, p0-p1이 짧은 변이 되게 돌린다
    e = [np.linalg.norm(p[(i + 1) % 4] - p[i]) for i in range(4)]
    if e[0] + e[2] > e[1] + e[3]:
        p = np.roll(p, -1, axis=0)
    # 끝 A → 끝 B 방향이 오른쪽(세로에 가까우면 아래쪽)을 향하도록 양 끝을 맞바꾼다
    d = (p[2] + p[3]) / 2 - (p[0] + p[1]) / 2
    if (d[0] < 0) if abs(d[0]) >= abs(d[1]) else (d[1] < 0):
        p = np.roll(p, 2, axis=0)
    # 외적의 부호로 회전 방향을 본다. 반대면 양 끝의 위치는 두고 각 짧은 변의 두 점만 바꾼다
    along, across = p[3] - p[0], p[1] - p[0]
    if along[0] * across[1] - along[1] * across[0] < 0:
        p = p[[1, 0, 3, 2]]
    return p


def build_layout(line: LineConfig, frame_size: tuple[int, int]) -> SampleLayout:
    """선 설정으로 샘플 배치를 만든다. frame_size는 (폭, 높이)."""
    w, h = frame_size
    if line.mode == "quad":
        layout = _quad_layout(line.points, line.num_samples, line.side_px)
    elif line.mode == "polyline":
        layout = _polyline_layout(line.points, line.num_samples, line.half_width_px, line.side_px)
    else:
        raise ValueError(f"알 수 없는 line.mode: {line.mode}")
    # 화면 밖으로 나간 점을 자른다. numpy의 음수 인덱스는 반대쪽 끝을 읽어 오류 없이 틀린 값을 준다
    np.clip(layout.xs, 0, w - 1, out=layout.xs)
    np.clip(layout.ys, 0, h - 1, out=layout.ys)
    return layout


def _quad_layout(points, n: int, side_px: float) -> SampleLayout:
    """네 모서리로 호모그래피를 구해, 펴진 직사각형에서 균일하게 놓은 샘플을 영상 좌표로 되돌린다."""
    if len(points) != 4:
        raise ValueError("quad 모드는 테이프 모서리 4점이 필요합니다.")
    p = order_quad(points)
    # 마주 보는 변의 평균을 직사각형 크기로 쓴다. p0→(0,0), p1→(0,W), p2→(L,W), p3→(L,0)에 대응시킨다
    length = (np.linalg.norm(p[1] - p[2]) + np.linalg.norm(p[3] - p[0])) / 2
    width = (np.linalg.norm(p[0] - p[1]) + np.linalg.norm(p[2] - p[3])) / 2
    rect = np.array([[0, 0], [0, width], [length, width], [length, 0]], dtype=np.float64)
    to_strip = cv2.getPerspectiveTransform(p.astype(np.float32), rect.astype(np.float32))
    to_img = np.linalg.inv(to_strip)

    # 길이를 n칸으로 나눠 각 칸 가운데에 샘플을 둔다. 원근으로 먼 쪽이 작게 보여도 바닥 위 간격은 같다
    step = length / n
    u = (np.arange(n) + 0.5) * step
    # 직사각형 좌표의 폭 방향 단위는 영상 px와 비슷한 크기이므로 side_px를 그대로 쓴다
    # across는 core가 앞, side가 뒤다. 이 순서라야 픽셀 배열의 앞 n_core개가 테이프 위가 된다
    across = [b * width for b in _ACROSS] + ([-side_px, width + side_px] if side_px > 0 else [])
    grid = np.array([[ui + a * step, b] for ui in u for b in across for a in _ALONG])
    pts = cv2.perspectiveTransform(grid.reshape(-1, 1, 2), to_img).reshape(n, -1, 2)
    centers = cv2.perspectiveTransform(
        np.stack([u, np.full(n, width / 2)], axis=1).reshape(-1, 1, 2), to_img).reshape(n, 2)
    return SampleLayout(np.rint(pts[..., 0]).astype(np.int32), np.rint(pts[..., 1]).astype(np.int32),
                        len(_ACROSS) * len(_ALONG), centers.astype(np.float32), p.astype(np.float32), True,
                        to_strip, (float(length), float(width)))


def _polyline_layout(points, n: int, half_width: float, side_px: float) -> SampleLayout:
    """점을 이은 꺾은선을 따라 영상 위 길이 기준으로 샘플을 놓는다."""
    if len(points) < 2:
        raise ValueError("polyline 모드는 2점 이상이 필요합니다.")
    p = np.asarray(points, dtype=np.float64)
    # 누적 길이로 각 샘플이 어느 구간에 속하는지 찾는다
    seg = np.diff(p, axis=0)
    seg_len = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg_len)])
    step = cum[-1] / n
    # core가 앞, side가 뒤다(앞 n_core개가 테이프 위가 되는 순서)
    across = [-half_width, 0.0, half_width]
    if side_px > 0:
        across += [-(half_width + side_px), half_width + side_px]
    xs, ys, centers = [], [], []
    for i in range(n):
        s = (i + 0.5) * step
        k = min(np.searchsorted(cum, s, side="right") - 1, len(seg) - 1)
        tangent = seg[k] / seg_len[k]
        normal = np.array([-tangent[1], tangent[0]])
        c = p[k] + tangent * (s - cum[k])
        centers.append(c)
        cell = [c + tangent * a * step + normal * b for b in across for a in _ALONG]
        xs.append([q[0] for q in cell])
        ys.append([q[1] for q in cell])
    return SampleLayout(np.rint(xs).astype(np.int32), np.rint(ys).astype(np.int32), 3 * len(_ALONG),
                        np.asarray(centers, dtype=np.float32), p.astype(np.float32), False, None, None)


def snap_to_tape(img: np.ndarray, points, radius: float = 6.0, end_inset: float = 12.0) -> list[list[float]]:
    """폴리라인 점을 선 직각 방향 ±radius px 안에서 가는 테이프의 중심으로 옮긴다.

    직각 방향 색 프로파일에서 바깥쪽(±radius~±3·radius)을 바닥색으로 보고,
    안쪽에서 바닥색과 크게 다른 구간의 무게중심을 테이프 중심으로 삼는다.
    양 끝점은 바로 옆에 덕트 밑동 같은 어두운 경계가 있어 거기로 끌려가기 쉬우므로,
    선 안쪽으로 end_inset px 들어간 곳에서 잰 테이프 위치를 끝점에 옮겨 쓴다(테이프는 짧은 구간에서 직선).
    """
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 2:
        return p.tolist()
    # Lab은 BGR보다 사람이 보는 색 차이에 가까워, 테이프와 바닥의 차이를 거리 하나로 재기 좋다
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    t = np.arange(-radius * 3, radius * 3 + 0.01, 0.5)   # 직각 방향 위치(0.5 px 간격)
    inner = np.abs(t) <= radius
    out = []
    for i, q in enumerate(p):
        # 이웃 두 점의 방향을 선 방향으로 본다(끝점은 이웃이 하나뿐)
        a, b = p[max(i - 1, 0)], p[min(i + 1, len(p) - 1)]
        tangent = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-tangent[1], tangent[0]])
        at = q
        if i in (0, len(p) - 1):
            # 끝점은 안쪽에서 재되 결과는 아래에서 q에 적용한다. 짧은 선이면 구간의 1/4까지만 들어간다
            to_next = p[1] - q if i == 0 else p[-2] - q
            span = np.linalg.norm(to_next)
            at = q + to_next / span * min(end_inset, span / 4)
        # 직각 방향으로 소수 좌표의 색을 보간해 읽는다(프로파일)
        coords = at + t[:, None] * normal
        prof = cv2.remap(lab, coords[:, 0].astype(np.float32).reshape(1, -1),
                         coords[:, 1].astype(np.float32).reshape(1, -1), cv2.INTER_LINEAR).reshape(-1, 3)
        # 바닥색은 바깥쪽의 중앙값으로 정한다. 한쪽에 다른 물체가 걸쳐도 평균보다 덜 흔들린다
        dev = np.linalg.norm(prof - np.median(prof[~inner], axis=0), axis=1)[inner]
        # 가장 다른 값의 절반 아래는 버린다. 바닥의 작은 얼룩이 무게중심을 끌고 가지 않게 한다
        w = np.clip(dev - 0.5 * dev.max(), 0, None)
        # 남은 값을 가중치로 무게중심을 구해 1 px보다 잘게 맞춘다. 차이가 전혀 없으면 옮기지 않는다
        shift = float((w * t[inner]).sum() / w.sum()) if w.sum() > 0 else 0.0
        out.append((q + shift * normal).tolist())
    return out


def find_tape(img: np.ndarray, a, b, search: float = 25.0, side: float = 3.5, stations: int = 41,
              tol: float = 1.0) -> list[list[float]]:
    """대충 그은 선분 a-b 근처(직각 방향 ±search px)에서 가는 테이프를 찾아 [끝, 가운데, 끝] 세 점을 돌려준다.

    선분을 따라 stations곳에서 직각 방향 색 프로파일을 보고, 양옆(±side px) 바닥과 모두 색이 다른 좁은 띠(가는 선)를
    후보로 모은다. 한쪽만 다른 경계(덕트 밑동·배수구 덮개 가장자리)는 반응하지 않는다.
    후보 중 한 직선에 가장 많이 늘어선 것을 테이프로 보고(바닥 화살표처럼 몇 곳에만 있는 것은 빠짐),
    테이프가 이어지는 구간까지만 남긴 뒤(끝을 덕트 위까지 길게 그어도 됨) snap_to_tape로 다듬는다.
    못 찾으면 ValueError.
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    length = float(np.linalg.norm(b - a))
    if length < 30:
        raise ValueError("선이 너무 짧습니다(30 px 이상 그으세요)")
    tan = (b - a) / length
    nrm = np.array([-tan[1], tan[0]])
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2Lab).astype(np.float32)
    # 1단계: 정거장 S곳(선분을 나눈 각 칸의 가운데)마다 직각 방향 T개 위치의 색을 읽는다.
    # 탐색 범위 끝에서도 양옆 바닥을 볼 수 있게 t를 pad만큼 더 넓게 잡는다
    step = 0.5
    ks = int(round(side / step))
    pad = ks + 2
    t = np.arange(-search - pad * step, search + pad * step + 1e-9, step)
    us = (np.arange(stations) + 0.5) / stations * length
    grid = a + us[:, None, None] * tan + t[None, :, None] * nrm
    prof = cv2.remap(lab, grid[..., 0].astype(np.float32), grid[..., 1].astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)                       # (S, T, 3)
    sm = (prof[:, :-2] + prof[:, 1:-1] + prof[:, 2:]) / 3                   # sm[:, i]는 t[i + 1] 주변 평균
    # 2단계: 위치마다 '가는 선다움'을 잰다. 가운데 색과 양옆 바닥 색의 차이 중 작은 쪽을 쓰므로, 양쪽 모두 달라야
    # 값이 크다. 덕트 밑동 같은 경계는 한쪽이 같은 색이라 0에 가까워진다
    idx = np.arange(pad, len(t) - pad)
    c, left, right = sm[:, idx - 1], sm[:, idx - 1 - ks], sm[:, idx - 1 + ks]
    resp = np.minimum(np.linalg.norm(c - left, axis=2), np.linalg.norm(c - right, axis=2))   # (S, n)
    tt = t[idx]
    # 정거장마다 응답이 큰 봉우리 세 개까지 후보로
    # 테이프가 가장 센 봉우리가 아닐 수 있어 여럿을 남기고, 어느 것이 테이프인지는 다음 단계의 직선 맞춤이 정한다.
    # 응답 5.0 미만은 바닥 무늬와 잡음으로 보고 버린다(Lab 거리)
    cand = []
    for s in range(stations):
        r = resp[s]
        peaks = np.flatnonzero((r[1:-1] >= r[:-2]) & (r[1:-1] > r[2:])) + 1
        for i in peaks[np.argsort(r[peaks])[::-1][:3]]:
            if r[i] >= 5.0:
                cand.append((s, us[s], tt[i], r[i]))
    if len(cand) < 8:
        raise ValueError("그은 선 근처에서 테이프를 찾지 못했습니다")
    cs, cu, ct, cw = (np.array(v) for v in zip(*cand))   # 정거장 번호, 선분 위 위치, 직각 방향 위치, 응답

    def hits(m: float, q: float) -> np.ndarray:
        """직선 t = m·u + q에서 tol 안에 후보가 있는 정거장을 표시한다 (S,) bool."""
        ok = np.abs(ct - (m * cu + q)) <= tol
        h = np.zeros(stations, bool)
        h[cs[ok].astype(int)] = True
        return h

    # 3단계: 후보 둘로 직선을 만들어 가장 많은 정거장을 지나는 직선을 고른다(RANSAC을 무작위 없이 모든 쌍에 하는 셈).
    # 후보가 정거장당 세 개 이하라 쌍의 수가 많지 않다
    best, best_score = None, -1.0
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            if cs[j] - cs[i] < stations // 4:   # 너무 가까운 두 점은 기울기가 부정확하다
                continue
            m = (ct[j] - ct[i]) / (cu[j] - cu[i])
            q = ct[i] - m * cu[i]
            ok = np.abs(ct - (m * cu + q)) <= tol
            # 점수는 직선이 지나는 정거장 수이고, 응답 합은 동점을 가르는 정도로만 더한다
            score = len(np.unique(cs[ok])) + 1e-3 * cw[ok].sum()
            if score > best_score:
                best, best_score = (m, q), score
    if best is None:
        raise ValueError("그은 선 근처에서 테이프를 찾지 못했습니다")
    # 두 점으로 만든 직선은 그 두 점의 오차를 그대로 안고 있으므로, 응답을 가중치로 최소제곱 맞춤을 한다
    for _ in range(2):   # 가까운 후보들로 다시 맞춤
        m, q = best
        ok = np.abs(ct - (m * cu + q)) <= tol
        best = tuple(np.polyfit(cu[ok], ct[ok], 1, w=cw[ok]))
    h = hits(*best)
    # 4단계: 직선 위에서 실제로 테이프가 있는 범위를 정한다
    # 테이프가 이어지는 가장 긴 구간(두 정거장까지 빈 곳은 이어 봄)
    runs, start, gap = [], None, 0
    for s in range(stations + 3):
        if s < stations and h[s]:
            if start is None:
                start = s
            last, gap = s, 0
        elif start is not None:
            gap += 1
            if gap > 2 or s >= stations:
                runs.append((start, last))
                start, gap = None, 0
    s0, s1 = max(runs, key=lambda r: r[1] - r[0]) if runs else (0, -1)
    # 그은 길이의 40%도 안 되면(최소 8곳) 우연히 늘어선 후보일 수 있어 거절한다
    if s1 - s0 + 1 < max(8, int(0.4 * stations)):
        raise ValueError("테이프로 보이는 선이 짧거나 끊겨 있습니다. 테이프를 따라 다시 그으세요")
    # 그은 범위 안에서 테이프가 끝났으면(덕트 밑동 등) 테이프가 확인된 마지막 정거장까지만 써서 경계에서 조금 띄운다
    u0 = us[s0] if s0 > 0 else 0.0
    u1 = us[s1] if s1 < stations - 1 else length
    # 선분 기준 좌표 (u, t)를 영상 좌표로 되돌리고, 좁은 범위에서 중심을 한 번 더 다듬어 세 점 순서를 정리한다
    m, q = best
    pts = [a + u * tan + (m * u + q) * nrm for u in (u0, (u0 + u1) / 2, u1)]
    return ends_and_middle(snap_to_tape(img, pts, radius=2.0))


def ends_and_middle(points) -> list[list[float]]:
    """polyline 점을 [끝, 가운데, 끝] 최대 세 점으로 정리한다(보정 화면에서 찍는 점).

    세 점보다 많으면(예전 보정) 양 끝과 선 길이의 절반 지점을 쓰고, 세 점이면 서로 가장 먼 두 점을 양 끝으로 본다.
    끝 하나가 영상에서 왼쪽(선이 세로에 가까우면 위쪽)에 오게 한다.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) > 3:
        cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        mid = [np.interp(cum[-1] / 2, cum, p[:, 0]), np.interp(cum[-1] / 2, cum, p[:, 1])]
        p = np.array([p[0], mid, p[-1]])
    elif len(p) == 3:
        # 찍은 순서를 믿지 않는다. 3 - i - j는 남은 한 점(가운데)의 인덱스다
        i, j = max([(0, 1), (0, 2), (1, 2)], key=lambda ij: np.linalg.norm(p[ij[0]] - p[ij[1]]))
        p = p[[i, 3 - i - j, j]]
    if len(p) >= 2:
        d = p[-1] - p[0]
        if (d[0] < 0) if abs(d[0]) >= abs(d[1]) else (d[1] < 0):
            p = p[::-1]
    return p.tolist()


class ShiftMonitor:
    """보정 때의 기준 영상 대비 카메라 이동량을 선 주변 영역의 위상 상관으로 잰다.

    화면 폭이 몇 px인 가는 테이프는 카메라가 2~3px만 밀려도 샘플이 테이프를 벗어나므로,
    삼각대가 건드려졌는지 계측 중에 알려 주기 위함이다.

    위상 상관: 두 영상을 푸리에 변환해 위상 차이만 남기고 역변환하면 평행 이동량 위치에 뾰족한 봉우리가 생긴다.
    크기를 버리고 위상만 보므로 밝기 변화에 강하고, 봉우리 주변을 보간해 1 px보다 잘게 잴 수 있다.
    회전과 확대는 재지 못한다. 카메라가 조금 밀린 정도면 선 주변은 평행 이동으로 볼 수 있다는 전제다.
    """

    def __init__(self, reference: np.ndarray, layout: SampleLayout, margin: int = 40):
        h, w = reference.shape[:2]
        # 샘플 중심을 감싼 사각형에 margin을 더한 영역만 본다. 멀리서 움직이는 사람과 차가 결과를 흔들지 않게 한다
        x0, y0 = np.floor(layout.centers.min(axis=0)).astype(int) - margin
        x1, y1 = np.ceil(layout.centers.max(axis=0)).astype(int) + margin
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        self.roi = (slice(y0, y1), slice(x0, x1))
        # Hanning 창은 영역 가장자리를 0으로 줄인다. 잘린 경계가 이동량 0에 가짜 봉우리를 만드는 것을 막는다
        self.window = cv2.createHanningWindow((x1 - x0, y1 - y0), cv2.CV_32F)
        self.ref = self._gray(reference)

    def _gray(self, img: np.ndarray) -> np.ndarray:
        """영역을 잘라 phaseCorrelate가 받는 회색 float32로 바꾼다."""
        return cv2.cvtColor(img[self.roi], cv2.COLOR_BGR2GRAY).astype(np.float32)

    def measure(self, img: np.ndarray) -> tuple[float, float, float]:
        """(dx, dy, 신뢰도). 신뢰도가 낮으면(약 0.3 미만) 장면이 많이 바뀐 것이라 이동량을 믿기 어렵다."""
        # 기준 → 현재 순서로 넘기므로 (dx, dy)는 장면이 옮겨 간 양이다. 선 좌표에 그대로 더하면 테이프를 따라간다
        (dx, dy), response = cv2.phaseCorrelate(self.ref, self._gray(img), self.window)
        return float(dx), float(dy), float(response)


def strip_height(layout: SampleLayout, out_w: int, margin: float = 2.0, max_h: int = 120) -> int:
    """strip_view 결과의 높이(quad 모드가 아니면 0)."""
    if layout.to_strip is None:
        return 0
    length, width = layout.strip_size
    return int(np.clip(out_w * width * (1 + 2 * margin) / length, 24, max_h))


def strip_view(img: np.ndarray, layout: SampleLayout, out_w: int, margin: float = 2.0,
               max_h: int = 120) -> np.ndarray | None:
    """테이프 띠를 펴서 본 버드아이뷰(앞뒤로 테이프 폭의 margin배만큼 여유를 둠)."""
    if layout.to_strip is None:
        return None
    length, width = layout.strip_size
    span = width * (1 + 2 * margin)
    out_h = strip_height(layout, out_w, margin, max_h)
    # 직사각형 좌표를 출력 크기로 늘리고, 폭 방향은 margin만큼 밀어 테이프 앞뒤 바닥도 보이게 한다
    s = np.array([[out_w / length, 0, 0], [0, out_h / span, out_h / span * margin * width], [0, 0, 1]])
    return cv2.warpPerspective(img, s @ layout.to_strip, (out_w, out_h), flags=cv2.INTER_LINEAR)

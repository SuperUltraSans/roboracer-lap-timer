"""출발선 상태 판정.

샘플점마다
  - 테이프 위 점들(core)의 평균색이 테이프 색 범위(HSV) 안에 있고
  - core와 양옆 바닥 점(side)의 기준 영상 대비 변화량(픽셀별 BGR 거리의 최댓값)이 임계값 이하이면 "보임".
프레임 전체로는
  - 가려진 샘플점 비율 ≥ min_occluded_ratio 이고
  - 연속으로 가려진 구간 길이 ≥ min_run 이면 "가려짐".

색과 차분을 함께 쓰는 이유: 색 판정은 테이프와 다른 색의 물체를 기준 영상 없이 잡지만 같은 색의 차는 못 잡고,
차분은 색과 상관없이 잡지만 기준 영상과 달라진 것이면 무엇에나 반응한다. 검은 테이프 위 검은 차는 색으로 구분되지
않아 차분이 전부이고, 그 차가 테이프 위에서 눈에 띄지 않아도 바닥을 덮으면 side 점이 바뀌어 잡힌다.

비율과 연속 구간을 함께 보는 이유: 차체는 한 덩어리라 이웃한 샘플을 이어서 가리지만, 잡음과 작은 오염은 흩어져 나온다.

이 모듈은 프레임마다 선의 상태만 낸다. 통과 여부와 시각은 timing.LapTimer가 이 결과를 이어 보고 정한다.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import DIFF_THRESHOLD_MAX, ColorConfig, DecisionConfig, DiffConfig
from .geometry import SampleLayout


@dataclass
class Detection:
    """한 프레임의 판정 결과. visible은 색과 차분을 모두 통과한 샘플, color_ok는 색만 본 결과, diff는 차분 변화량이다."""

    visible: np.ndarray        # (N,) bool
    color_ok: np.ndarray       # (N,) bool
    diff: np.ndarray           # (N,) float32
    occluded_ratio: float      # 판정에서 뺀 샘플을 제외하고 가려진 샘플 수 / 전체 샘플 수
    max_run: int               # 가려진 샘플이 가장 길게 이어진 길이
    run_start: int             # 가장 긴 가려짐 구간의 시작 샘플 인덱스(-1이면 없음)
    occluded: bool             # 가려짐 판정
    intact: bool               # 선 온전 판정(가려진 비율 ≤ clear_ratio)
    masked: np.ndarray | None = None  # (N,) bool — 계속 가려져 판정에서 잠시 뺀 샘플


class LineDetector:
    """프레임을 받아 Detection을 낸다. 샘플 좌표가 바뀌면 새로 만든다.

    프레임 사이에 이어지는 상태는 계속 가려진 샘플의 기록(masked, _hidden_since)뿐이다.
    """

    def __init__(self, layout: SampleLayout, color: ColorConfig, diff: DiffConfig,
                 decision: DecisionConfig, reference: np.ndarray | None = None):
        self.layout = layout
        self.color = color
        self.diff = diff
        self.decision = decision
        # 샘플 픽셀별 기준 영상 주변 범위 (하한, 상한) 각 (N, P, 3)
        self.ref_range: tuple[np.ndarray, np.ndarray] | None = None
        self._reset_mask()
        if reference is not None:
            self.set_reference(reference)

    def _reset_mask(self) -> None:
        """계속 가려진 샘플 기록을 지운다. 기준 영상이 바뀌면 샘플 상태를 처음부터 다시 봐야 한다."""
        self.masked = np.zeros(self.layout.n, bool)          # 판정에서 잠시 뺀 샘플
        self._hidden_since = np.full(self.layout.n, np.nan)  # 샘플별로 가려지기 시작한 시각(보이는 동안 NaN)

    def pixels(self, img: np.ndarray) -> np.ndarray:
        """샘플점별 픽셀값 (N, P, 3) float32."""
        return img[self.layout.ys, self.layout.xs].astype(np.float32)

    def core_color(self, img: np.ndarray) -> np.ndarray:
        """샘플점별 테이프 위 평균 BGR (N, 3)."""
        return self.pixels(img)[:, :self.layout.n_core].mean(axis=1)

    def diff_values(self, px: np.ndarray) -> np.ndarray:
        """샘플점별 기준 영상 대비 변화량 (N,) — 점별로 기준 범위를 벗어난 BGR 거리의 최댓값."""
        lo, hi = self.ref_range
        # 채널별로 범위를 벗어난 만큼만 남는다(범위 안이면 0). 두 항 중 하나만 0이 아니므로 더해도 된다
        out = np.maximum(px - hi, 0) + np.maximum(lo - px, 0)
        # 평균이 아니라 최댓값을 쓴다. 평균이면 샘플 일부만 덮은 차체 앞쪽 끝이 묽어져 통과 시각이 늦어진다
        return np.sqrt((out ** 2).sum(axis=2)).max(axis=1)

    def set_reference(self, img: np.ndarray) -> None:
        """차분의 기준이 되는 빈 트랙 영상을 정한다."""
        # 기준값을 픽셀 하나가 아니라 주변 (2t+1)x(2t+1)의 최솟값~최댓값 범위로 둔다(채널별).
        # 카메라가 1px 흔들리거나 압축으로 경계가 번져도 그 범위 안이면 변화로 보지 않는다
        t = max(0, int(self.diff.tolerance_px))
        if t:
            # 영상 전체에 침식·팽창을 한 번 하면 픽셀마다 주변 최솟값·최댓값을 구한 것과 같다
            k = np.ones((2 * t + 1, 2 * t + 1), np.uint8)
            lo_img, hi_img = cv2.erode(img, k), cv2.dilate(img, k)
        else:
            lo_img = hi_img = img
        self.ref_range = (self.pixels(lo_img), self.pixels(hi_img))
        self._reset_mask()

    def process(self, img: np.ndarray, t: float | None = None) -> Detection:
        """t(초)를 주면 계속 가려진 샘플을 판정에서 잠시 빼는 처리(decision.stuck_s)를 한다."""
        px = self.pixels(img)
        n = len(px)
        if self.color.enabled:
            # 색은 테이프 위 점(core)만 본다. 평균을 낸 뒤 HSV로 바꿔 픽셀 하나의 압축 잡음을 줄이고,
            # 원형 값인 H를 직접 평균 내는 문제도 피한다
            color_ok = hsv_in_range(bgr_to_hsv(px[:, :self.layout.n_core].mean(axis=1)), self.color)
        else:
            color_ok = np.ones(n, bool)
        if self.diff.enabled and self.ref_range is not None:
            diff = self.diff_values(px)
            diff_ok = diff <= self.diff.threshold
        else:
            diff = np.zeros(n, np.float32)
            diff_ok = np.ones(n, bool)
        # 어느 쪽이든 어긋나면 가려진 것으로 본다. 같은 색의 차는 색을 통과해도 차분에서 걸린다
        visible = color_ok & diff_ok
        d = self.decision
        # masked의 &=, |=는 제자리 연산이라 self.masked가 함께 바뀌어 다음 프레임으로 이어진다
        masked = self.masked
        masked &= ~visible                 # 다시 보이면 바로 판정에 복귀
        # 뺀 샘플은 가려진 것으로 세지 않는다. 분모는 그대로 전체 샘플 수이고, 뺀 자리에서 연속 구간이 끊긴다
        hidden = ~visible & ~masked
        ratio = float(hidden.mean())
        run, start = longest_run(hidden)
        occluded = ratio >= d.min_occluded_ratio and run >= d.min_run
        if t is not None and d.stuck_s > 0:
            # 샘플별로 가려지기 시작한 시각을 재고, 다시 보이면 지운다
            since = self._hidden_since
            since[visible] = np.nan
            since[~visible & np.isnan(since)] = t
            if not occluded:
                # 선 전체로는 가려짐이 아닌데 일부 샘플만 오래 가려져 있으면 배경이 바뀐 것으로 본다.
                # 차가 선 위에 멈춘 경우(가려짐 판정)는 빼지 않고 장시간 가림 경고로 넘긴다
                # hidden은 이미 계산했으므로 새로 뺀 샘플은 다음 프레임 판정부터 적용된다
                masked |= ~visible & (t - since >= d.stuck_s)
        # masked는 다음 프레임에 제자리로 바뀌므로 결과에는 사본을 넘긴다
        return Detection(visible, color_ok, diff, ratio, run, start, occluded=occluded,
                         intact=ratio <= d.clear_ratio, masked=masked.copy())


def bgr_to_hsv(bgr: np.ndarray) -> np.ndarray:
    """BGR 값 (M, 3)을 HSV uint8 (M, 3)으로 바꾼다. uint8이어야 H가 OpenCV 범위 0~179로 나온다."""
    # cvtColor는 영상 모양을 받으므로 M×1 영상으로 잠깐 바꾼다
    px = np.clip(np.rint(bgr), 0, 255).astype(np.uint8).reshape(-1, 1, 3)
    return cv2.cvtColor(px, cv2.COLOR_BGR2HSV).reshape(-1, 3)


def hsv_in_range(hsv: np.ndarray, c: ColorConfig) -> np.ndarray:
    """HSV 값 (M, 3)이 색 범위 안인지 점별로 돌려준다."""
    h, s, v = (hsv[:, i].astype(np.int32) for i in range(3))
    if c.h_lo <= c.h_hi:
        h_ok = (h >= c.h_lo) & (h <= c.h_hi)
    else:  # 0/180 경계를 넘는 범위(빨강 등)
        h_ok = (h >= c.h_lo) | (h <= c.h_hi)
    return h_ok & (s >= c.s_lo) & (s <= c.s_hi) & (v >= c.v_lo) & (v <= c.v_hi)


def longest_run(mask: np.ndarray) -> tuple[int, int]:
    """True가 연속된 가장 긴 구간의 (길이, 시작 인덱스)."""
    if not mask.any():
        return 0, -1
    # 앞뒤에 0을 붙여 차분하면 +1이 구간 시작, -1이 구간 끝(마지막 True의 다음 인덱스)이 된다
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    k = int(np.argmax(ends - starts))
    return int(ends[k] - starts[k]), int(starts[k])


# ---------------------------------------------------------------- 자동 임계값

def auto_color_range(hsv: np.ndarray, h_margin: int = 8, s_margin: int = 50, v_margin: int = 60,
                     achromatic_s: int = 60, dark_v: int = 80) -> dict:
    """빈 트랙에서 모은 테이프 샘플 HSV(M, 3)로 색 범위를 제안한다.

    margin은 조명이 조금 바뀌어도 테이프가 범위를 벗어나지 않게 두는 여유다.
    밝기 중앙값이 dark_v 미만이면 어두운 테이프로, 채도 중앙값이 achromatic_s 미만이면 무채색 테이프로 본다.
    """
    h, s, v = (hsv[:, i].astype(np.float64) for i in range(3))
    rng = {"s_lo": int(max(0, s.min() - s_margin)), "s_hi": 255,
           "v_lo": int(max(0, v.min() - v_margin)), "v_hi": int(min(255, v.max() + v_margin))}
    if np.median(v) < dark_v:
        # 어두운(검은) 테이프는 약간의 색 틴트만으로도 H·S가 크게 흔들리므로 밝기로만 본다
        rng.update(h_lo=0, h_hi=179, s_lo=0, s_hi=255)
        return rng
    if np.median(s) < achromatic_s:
        # 흰색·회색 테이프는 색상(H)이 의미 없으므로 채도 상한과 밝기로만 본다
        rng.update(h_lo=0, h_hi=179, s_lo=0, s_hi=int(min(255, s.max() + s_margin)))
        return rng
    # H는 0과 180이 이어진 원형 값이다. 그냥 평균 내면 빨강(1과 179)이 청록(90)이 되므로 각도로 바꿔 원형 평균을 낸다
    ang = h * (2 * np.pi / 180)
    center = np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2 % 180
    d = (h - center + 90) % 180 - 90    # 중심에서 각 샘플까지의 부호 있는 차이(-90~90)
    lo, hi = center + d.min() - h_margin, center + d.max() + h_margin
    if hi - lo >= 179:                  # 범위가 한 바퀴를 덮으면 색상을 거르지 않는다
        rng.update(h_lo=0, h_hi=179)
    else:
        # 범위가 0/180 경계를 넘으면 % 180 뒤에 h_lo > h_hi가 되고, hsv_in_range가 이를 경계를 넘는 범위로 읽는다
        rng.update(h_lo=int(np.floor(lo)) % 180, h_hi=int(np.ceil(hi)) % 180)
    return rng


def auto_diff_threshold(noise: np.ndarray, floor: float = 25.0, factor: float = 3.0,
                        cap: float = DIFF_THRESHOLD_MAX) -> float:
    """빈 트랙 프레임들의 기준 대비 변화량으로 차분 임계값을 제안한다.

    기준 영상을 찍는 동안 선 근처에서 사람이 움직이면 '잡음'이 부풀어 임계값이 200을 넘기도 한다.
    그러면 차분 판정이 사실상 꺼져, 검은 테이프 위를 지나는 검은 차를 못 잡으므로 cap에서 자른다.
    """
    if noise.size == 0:
        return 40.0  # 잴 프레임이 없으면 DiffConfig 기본값
    # 빈 트랙에서 거의 넘지 않는 값(상위 0.1%)의 factor배. floor는 잡음이 적게 재졌을 때 지나치게 민감해지는 것을 막는다
    return float(np.clip(factor * np.percentile(noise, 99.9), floor, cap))

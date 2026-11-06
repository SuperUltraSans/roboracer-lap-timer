"""시험용 합성 장면: 회색 바닥 위 테이프 띠와, 일정 주기로 선을 지나가는 차량(사각형).

카메라 없이 판정을 시험하려고 만든다. 차량이 선을 지나는 시각을 계산으로 알 수 있어 판정 결과와 바로 견줄 수 있다.
test_core.py와 test_pipeline.py가 쓴다.
"""
from __future__ import annotations

import numpy as np
import cv2

W, H = 640, 360
# 약간 기울어진 테이프 띠(네 모서리, 테두리 순서)
TAPE = [(100, 200), (540, 188), (540, 202), (100, 214)]


def background(tape_bgr=(40, 40, 200), floor=110, seed=0) -> np.ndarray:
    """차량이 없는 기준 장면. 바닥 무늬를 seed로 고정해 부를 때마다 같은 그림이 나온다."""
    rng = np.random.default_rng(seed)
    img = np.clip(floor + rng.normal(0, 6, (H, W, 3)), 0, 255).astype(np.uint8)
    cv2.fillConvexPoly(img, np.array(TAPE, np.int32), tape_bgr)
    return img


def car_y(t: float, period: float, speed_px: float, line_y: float = 207.0) -> float:
    """차량 앞면(y가 작은 쪽)의 위치. 각 주기의 t=period/2 순간에 line_y를 지난다(아래→위로 주행)."""
    phase = (t % period) - period / 2
    return line_y - speed_px * phase


def frame_at(bg: np.ndarray, t: float, period: float, speed_px: float, car_x: int = 300,
             car_w: int = 40, car_h: int = 30, car_bgr=(30, 30, 30), noise_seed: int | None = None) -> np.ndarray:
    """시각 t의 프레임. noise_seed를 주면 프레임마다 다른 센서 잡음을 더한다."""
    img = bg.copy()
    y = car_y(t, period, speed_px)
    y0 = int(np.ceil(y))  # 올림: 그려진 앞면이 계산한 위치보다 앞서지 않게 한다(차량은 y가 줄어드는 쪽으로 달린다)
    if -car_h < y0 < H:
        cv2.rectangle(img, (car_x, y0), (car_x + car_w, y0 + car_h), car_bgr, -1)
    if noise_seed is not None:
        rng = np.random.default_rng(noise_seed)
        img = np.clip(img.astype(np.int16) + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)
    return img

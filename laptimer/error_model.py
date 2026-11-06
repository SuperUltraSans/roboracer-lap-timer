"""카메라가 출발선 연직면 밖에 있을 때의 시차 오차 모델.

카메라를 (진행 방향 -D, 높이 H)에 두면, 높이 h인 차체 점은 실제로 선에 닿기 d = D·h/H 전에 선을 가린다.

유도: 카메라에서 바닥의 선(0, 0)으로 가는 시선은 높이 h에서 x = -D·h/H를 지난다(닮은 삼각형).
차체 점이 그 위치에 오는 순간 선이 가려지므로, 통과 시각은 속도 v일 때 d/v만큼 일찍 기록된다.

랩타임은 두 통과 시각의 차이라서 d/v가 양쪽에 들어가 대부분 상쇄되고, 두 통과의 속도 차이만큼만 오차로 남는다.
카메라를 선 바로 위(D = 0)에 두면 시차 오차가 없고, 그때는 프레임 간격(frame_quantization)이 오차를 정한다.
"""
from __future__ import annotations


def occlusion_offset(H: float, D: float, h: float) -> float:
    """선을 미리(진출 쪽 배치면 늦게) 가리는 거리 d [m]."""
    if H <= 0 or h >= H:
        raise ValueError("카메라 높이 H는 0보다 크고 차체 높이 h보다 커야 합니다.")
    return D * h / H


def crossing_time_offset(d: float, v: float) -> float:
    """통과 1회의 시각 어긋남 d/v [s]."""
    return d / v


def lap_time_error(d: float, v1: float, v2: float) -> float:
    """연속한 두 통과 속도가 v1, v2일 때 랩타임 오차 d·(1/v2 − 1/v1) [s]. 부호는 (실제 랩타임 − 측정 랩타임)."""
    return d * (1 / v2 - 1 / v1)


def frame_quantization(fps: float) -> float:
    """프레임 양자화로 인한 통과 1회당 최대 오차 [s]."""
    return 1 / fps

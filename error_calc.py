"""시차 오차 계산기.

카메라가 출발선 바로 위에 있지 않으면 차체는 선에 닿기 d = D·h/H 앞에서 선을 가린다.
매 통과에 같은 d가 끼므로 속도가 같으면 랩타임에서 지워지고, 두 통과의 속도 차이만큼만 오차로 남는다.
카메라를 어디에 둘지 정할 때 쓴다. 계산식은 laptimer/error_model.py에 있다.

예) python error_calc.py --H 2.0 --D 1.0 --h 0.2 --v1 5.0 --v2 5.5 --fps 90
    python error_calc.py --examples      # 예시 두 줄
"""
from __future__ import annotations

import argparse

from laptimer.error_model import crossing_time_offset, frame_quantization, lap_time_error, occlusion_offset

EXAMPLES = [  # (H, D, h, v1, v2) — 예시(가정값)
    (2.0, 1.0, 0.2, 5.0, 5.5),
    (1.5, 1.5, 0.2, 4.0, 6.0),
]


def report(H, D, h, v1, v2, fps, v_start) -> None:
    """한 경우의 시차 거리, 통과 시각 어긋남, 랩타임 오차를 프레임 양자화 오차와 나란히 출력한다."""
    d = occlusion_offset(H, D, h)
    err = lap_time_error(d, v1, v2)
    q = frame_quantization(fps)
    print(f"H={H} m, D={D} m, h={h} m  →  d = D·h/H = {d:.3f} m")
    print(f"  통과 시각 어긋남: v={v1} m/s에서 {crossing_time_offset(d, v1) * 1000:.1f} ms, "
          f"v={v2} m/s에서 {crossing_time_offset(d, v2) * 1000:.1f} ms")
    print(f"  랩타임 오차 d·(1/v2−1/v1) = {err * 1000:+.1f} ms  (크기 {abs(err) * 1000:.1f} ms)")
    print(f"  참고: {fps:g} fps 프레임 양자화 오차는 통과 1회당 최대 {q * 1000:.1f} ms")
    if v_start:  # 출발 직후에는 속도가 낮아 어긋남(d/v)이 특히 크다
        print(f"  정지 출발 첫 통과(v={v_start} m/s): 어긋남 {crossing_time_offset(d, v_start) * 1000:.0f} ms")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--H", type=float, help="카메라 높이 [m]")
    ap.add_argument("--D", type=float, help="카메라와 출발선 사이의 진행 방향 거리 [m]")
    # --h는 --help의 줄임과 겹치지만 정확히 같은 이름이 우선한다(도움말은 -h나 --help)
    ap.add_argument("--h", type=float, help="선을 가리는 차체 부분의 높이 [m] (최대 높이를 넣으면 상한)")
    ap.add_argument("--v1", type=float, help="앞 통과 속도 [m/s]")
    ap.add_argument("--v2", type=float, help="뒤 통과 속도 [m/s]")
    ap.add_argument("--fps", type=float, default=60.0, help="계측 fps (USB 2.0 Brio 60, USB 3.0이면 90)")
    ap.add_argument("--v-start", type=float, default=1.0, help="정지 출발 직후 첫 통과 속도 [m/s]")
    ap.add_argument("--examples", action="store_true", help="예시 계산")
    a = ap.parse_args()
    if a.examples:
        for ex in EXAMPLES:
            report(*ex, a.fps, a.v_start)
        return
    if None in (a.H, a.D, a.h, a.v1, a.v2):
        ap.error("--H --D --h --v1 --v2 를 모두 지정하거나 --examples 를 쓰세요.")
    report(a.H, a.D, a.h, a.v1, a.v2, a.fps, a.v_start)


if __name__ == "__main__":
    main()

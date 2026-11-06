"""Brio 웹캠 모델 식별과 fps 실측.

python probe_camera.py                       # 720p 90/60, 1080p 60/30 모드를 자동·수동 노출로 각각 측정
python probe_camera.py --device "<이름 일부>"   # 다른 카메라. 생략하면 설정의 카메라, 설정이 없으면 BRIO
python probe_camera.py --seconds 10 --exposure -7
python probe_camera.py --modes 1280x720@90 --manual-only

사양표의 fps는 USB 연결과 노출 설정에 따라 실제로 나오지 않을 수 있어 모드별로 직접 잰다.
출력 순서: 1. 연결된 카메라 → 2. 드라이버가 알려 주는 지원 모드 → 3. fps 실측 → 4. 어떤 모드를 쓸지 판단.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import time

import laptimer  # noqa: F401  cv2보다 먼저 (MSMF 설정)
import cv2

from laptimer.camera import CameraError, open_camera
from laptimer.config import CameraConfig, Config
from laptimer.devices import (default_backend, identify_model, list_devices, list_dshow_formats,
                              resolve_device, windows_usb_link)
from laptimer.paths import app_dir


def configured_device() -> str:
    """설정에 적힌 카메라. 설정 파일이 없으면 기본값."""
    path = app_dir() / "config.json"
    return Config.load(path).camera.device if path.exists() else CameraConfig().device


def measure(cam: CameraConfig, seconds: float) -> dict:
    """cam 설정으로 seconds초 동안 프레임 간격을 재서 fps·간격·드롭을 돌려준다. 프레임이 3개 미만이면 fps 0."""
    cap, info = open_camera(cam)
    ts = []
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        # 디코딩(retrieve) 없이 grab만 한다. 처리 속도가 아니라 카메라가 내는 속도를 재려는 것이다
        if cap.grab():
            ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) if info.ts_source == "camera" else time.perf_counter() * 1000)
    cap.release()
    if len(ts) < 3:
        return {"info": info, "fps": 0.0}
    dt = [b - a for a, b in zip(ts, ts[1:])]
    med = statistics.median(dt)  # 평균과 달리 드문 드롭에 흔들리지 않는 '정상 간격'. 1.5배를 넘으면 드롭으로 본다
    return {"info": info, "fps": (len(ts) - 1) / ((ts[-1] - ts[0]) / 1000), "dt_med": med, "dt_max": max(dt),
            "drops": sum(round(d / med) - 1 for d in dt if d > 1.5 * med)}


def main() -> None:
    """장치 목록, 지원 모드, fps 실측, 판단을 차례로 출력한다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default=configured_device(), help="카메라 이름 일부 또는 번호 (기본: 설정의 카메라)")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--seconds", type=float, default=5.0)
    # -7 = 1/128 s ≈ 7.8 ms(90fps 프레임 간격 11.1 ms 이내). 노출이 프레임 간격보다 길면 fps가 떨어진다
    ap.add_argument("--exposure", type=float, default=-7.0, help="수동 노출 측정값 (Windows: log2 초)")
    ap.add_argument("--modes", default="1280x720@90,1280x720@60,1920x1080@60,1920x1080@30")
    ap.add_argument("--manual-only", action="store_true")
    a = ap.parse_args()
    backend = default_backend() if a.backend == "auto" else a.backend

    print("== 1. 연결된 카메라 ==")
    for d in list_devices(backend):
        m = identify_model(d)
        print(f"  [{d.index}] {d.name}  VID:PID={d.vid}:{d.pid}  → {m.model if m else '-'}")
    try:
        index, dev = resolve_device(a.device, backend)
    except LookupError as e:
        raise SystemExit(f"[오류] {e}")
    model = identify_model(dev) if dev else None
    print(f"\n대상: [{index}] {dev.name if dev else a.device}")
    if model:
        print(f"  추정 모델: {model.model} — 공식 최고 fps 모드 {model.best_mode}. {model.note}")

    link = windows_usb_link(dev.vid, dev.pid) if dev else None
    if link:
        print(f"  USB 연결: {link}")

    four_k = None
    if sys.platform == "win32":
        print("\n== 2. 지원 모드 (DirectShow) ==")
        try:
            from laptimer.devices import list_dshow_devices
            # DirectShow 번호는 MSMF 번호와 다를 수 있어 이름으로 같은 카메라를 찾는다
            ds = next((d for d in list_dshow_devices() if dev and d.name == dev.name), None)
            fmts = list_dshow_formats(ds.index if ds else index)
            best: dict[tuple, float] = {}
            for f in fmts:
                key = (f["format"], f["width"], f["height"])
                best[key] = max(best.get(key, 0), f["fps_max"])
            for (fmt, w, h), fps in sorted(best.items(), key=lambda kv: (kv[0][0], -kv[0][1] * kv[0][2])):
                if fmt == "MJPG" or w * h >= 1280 * 720:  # 출력이 길어지지 않게 MJPG가 아닌 저해상도 모드는 뺀다
                    print(f"  {fmt:5s} {w:4d}x{h:<4d} 최고 {fps:g} fps")
            # USB 2.0에서는 대역폭이 모자라 4K 모드가 목록에서 빠지므로, 4단계에서 USB 연결의 단서로 쓴다
            four_k = any(w >= 3840 for (_, w, _) in best)
            print(f"  4K 모드: {'있음' if four_k else '없음'}")
        except Exception as e:  # pygrabber 미설치 등
            print(f"  (조회 실패: {e})")

    print(f"\n== 3. fps 실측 ({a.seconds:g}초씩) ==")
    results = []
    for mode in a.modes.split(","):
        size, fps = mode.split("@")
        w, h = map(int, size.lower().split("x"))
        # 자동 노출은 어두우면 노출 시간을 늘려 fps가 떨어질 수 있으므로 수동 노출과 따로 잰다
        for label, exposure in ([] if a.manual_only else [("자동노출", None)]) + [(f"수동노출 {a.exposure:g}", a.exposure)]:
            cam = CameraConfig(device=str(index), backend=backend, width=w, height=h, fps=float(fps),
                               exposure=exposure, focus=None)
            try:
                r = measure(cam, a.seconds)
            except CameraError as e:
                print(f"  요청 {mode:14s} {label:12s} → 실패: {e}")
                continue
            info = r["info"]
            results.append((mode, label, info, r))
            print(f"  요청 {mode:14s} {label:12s} → 협상 {info.width}x{info.height} 드라이버 {info.fps:5.1f} fps | "
                  f"실측 {r['fps']:5.1f} fps, 간격 중앙 {r.get('dt_med', 0):.2f} ms, 최대 {r.get('dt_max', 0):.2f} ms, "
                  f"드롭 {r.get('drops', 0)} (타임스탬프 {info.ts_source}, 노출 설정 {info.controls.get('exposure')})")

    print("\n== 4. 판단 ==")
    # 계측은 수동 노출로 하므로 수동 노출 결과로만 판단한다. 여기서 _는 버리는 값이 아니라 측정 라벨이다
    best_720 = max((r["fps"] for m, _, info, r in results if info.height == 720 and "수동" in _), default=0)
    print(f"  720p 수동노출 최고 실측 {best_720:.1f} fps (프레임 간격 {1000 / best_720:.1f} ms)" if best_720 else
          "  720p 측정 결과 없음")
    if model and model.best_fps >= 90:
        if best_720 >= 85:  # 측정 오차를 감안해 90 fps가 나온 것으로 본다
            print("  → 원조 Brio 4K 720p 90fps를 메인 계측 카메라로 사용")
        elif (link and "2.0" in link) or four_k is False:
            print(f"  → USB 2.0 연결: 720p {best_720:.0f}fps로 운영 (90fps가 필요하면 USB 3.0 포트·케이블로 연결)")
        else:
            print("  → 원조 Brio 4K지만 90fps가 나오지 않음. 노출 설정(-7 이하)과 USB 연결을 확인하세요.")
    elif model and model.best_fps >= 60:
        print("  → 60fps 모델: 시간 해상도를 우선한다면 ZED WVGA 100fps 사용 검토")
    elif model:
        print("  → 30fps 모델: ZED 우선 검토")


if __name__ == "__main__":
    main()

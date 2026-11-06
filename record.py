"""원본 녹화 (판정 없이). 백업 녹화나 오프라인 시험용 데이터 수집에 쓴다.

python record.py --seconds 300
python record.py --seconds 300 --exposure -6 --gain 64
python record.py --seconds 300 --camera "<이름 일부>"

결과: sessions/raw_<시각>/video.avi + frames.csv(프레임별 카메라 타임스탬프)
나중에 lap_timer.py --video ... --frames-csv ... 로 그대로 재생 판정할 수 있다.
런처의 [백업 녹화] 버튼도 이 도구를 실행한다.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import laptimer  # noqa: F401  cv2보다 먼저 (MSMF 설정)
from laptimer.camera import CameraError, LiveSource, open_camera
from laptimer.config import Config
from laptimer.paths import app_dir, stop_requested
from laptimer.recorder import Session

ROOT = app_dir()


def main() -> None:
    """카메라를 열고 정해진 시간 동안 프레임과 타임스탬프를 세션 폴더에 저장한다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"), help="카메라 설정을 읽을 파일(없으면 기본값)")
    ap.add_argument("--camera", help="카메라 이름 일부 또는 번호 (기본: 설정의 카메라)")
    ap.add_argument("--seconds", type=float, default=300)
    ap.add_argument("--exposure", type=float)
    ap.add_argument("--gain", type=float)
    ap.add_argument("--fps", type=float)
    ap.add_argument("--out", default=str(ROOT / "sessions"))
    a = ap.parse_args()

    cfg_path = Path(a.config).resolve()
    cfg = Config.load(cfg_path) if cfg_path.exists() else Config()
    for k in ("exposure", "gain", "fps"):
        if getattr(a, k) is not None:
            setattr(cfg.camera, k, getattr(a, k))
    if a.camera:
        cfg.camera.device = a.camera
    try:
        cap, info = open_camera(cfg.camera)
    except (CameraError, LookupError) as e:
        raise SystemExit(f"[오류] {e}")
    session = Session(Path(a.out), cfg, cfg_path, asdict(info), (info.width, info.height), info.fps,
                      record_video=True, name=f"raw_{datetime.now():%Y%m%d_%H%M%S}")
    session.log(f"카메라: {info.name} {info.width}x{info.height} 드라이버 {info.fps:.2f} fps, "
                f"타임스탬프={info.ts_source}, 제어={info.controls}")
    src = LiveSource(cap, info).start()
    interval = 1.0 / info.fps if info.fps else None  # 드라이버가 보고한 fps로 잡은 정상 프레임 간격
    prev_t = None
    drops = 0
    end = time.perf_counter() + a.seconds
    last_report = time.perf_counter()
    try:
        while time.perf_counter() < end:
            fr = src.read()
            if fr is None:
                session.log(f"[오류] {src.error}")
                break
            dt = None if prev_t is None else fr.t - prev_t
            # 간격이 정상의 1.5배를 넘으면 그사이 프레임이 버려진 것으로 보고 장수를 추정한다
            dropped = int(round(dt / interval)) - 1 if dt and interval and dt > 1.5 * interval else 0
            drops += dropped
            # 판정이 없으므로 det=None, state="". analyze_session은 이 빈 칸으로 원본 녹화를 알아본다
            session.log_frame(fr, session.write_frame(fr.image), None if dt is None else dt * 1000,
                              dropped, None, "")
            prev_t = fr.t
            if time.perf_counter() - last_report >= 10:
                session.flush()  # 프로그램이 갑자기 죽어도 frames.csv를 잃는 양이 10초분을 넘지 않게 한다
                session.log(f"녹화 {fr.idx + 1}프레임, 드롭 추정 {drops}, 남은 {end - time.perf_counter():.0f}초")
                last_report = time.perf_counter()
            if fr.idx % 30 == 0 and stop_requested():  # 파일 확인은 프레임마다 할 필요가 없다
                session.log("런처의 중지 요청으로 종료")
                break
    except KeyboardInterrupt:
        session.log("Ctrl+C로 종료")
    finally:
        # 캡처를 먼저 세운 뒤 세션을 닫는다. close()가 녹화 큐를 비우고 영상 파일을 제대로 닫는다
        src.stop()
        session.close()
    print(f"저장 위치: {session.dir}")


if __name__ == "__main__":
    main()

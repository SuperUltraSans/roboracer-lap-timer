"""RoboRacer 랩타임 계측 exe 진입점.

인자 없이 실행하면 런처 창을 띄운다. 첫 인자가 도구 이름이면 그 도구를 실행한다(런처가 이렇게 띄움).
    RoboRacer_Lap_Timer.exe                          런처
    RoboRacer_Lap_Timer.exe lap_timer [옵션...]      계측
    RoboRacer_Lap_Timer.exe calibrate [옵션...]      보정 (probe_camera, record, analyze_session, error_calc도 같음)

스마트 앱 컨트롤이 서명 없는 exe를 막는 PC에서는 서명된 Python으로 같은 런처를 띄운다.
    .venv\\Scripts\\pythonw.exe app.py --app-dir RoboRacer_Lap_Timer   (설정·세션은 --app-dir 폴더에 저장)

PyInstaller로 묶으면 exe가 하나뿐이므로, 각 도구를 첫 인자로 고르게 해 한 exe가 런처도 도구도 되게 했다.
소스로 실행해도 같은 경로를 탄다.
"""
from __future__ import annotations

import os
import sys

import laptimer  # noqa: F401  cv2보다 먼저 (MSMF 설정)

TOOLS = ("lap_timer", "calibrate", "probe_camera", "record", "analyze_session", "error_calc")


def tool_main(name: str):
    """도구 이름에 맞는 모듈의 main 함수를 돌려준다."""
    # PyInstaller가 찾을 수 있게 명시적으로 import한다
    if name == "lap_timer":
        import lap_timer as m
    elif name == "calibrate":
        import calibrate as m
    elif name == "probe_camera":
        import probe_camera as m
    elif name == "record":
        import record as m
    elif name == "analyze_session":
        import analyze_session as m
    else:
        import error_calc as m
    return m.main


def run_tool(name: str, args: list[str]) -> None:
    """출력 스트림을 정리하고 도구를 실행한다. 도구들은 argparse로 sys.argv를 읽으므로 인자를 거기에 넣어 넘긴다."""
    if sys.stdout is None:  # 콘솔도 파이프도 없이 실행된 경우(창 모드 exe를 직접 인자와 함께 실행)
        from laptimer.paths import app_dir
        log_dir = app_dir() / "logs"
        log_dir.mkdir(exist_ok=True)
        sys.stdout = sys.stderr = open(log_dir / f"{name}.log", "a", encoding="utf-8", buffering=1)
    # 런처 로그 칸에 바로 보이게 줄마다 내보내고, 못 쓰는 글자가 있어도 죽지 않게 한다
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.argv = [name, *args]
    tool_main(name)()


def main() -> None:
    """--app-dir를 처리한 뒤 도구 또는 런처를 실행한다."""
    if len(sys.argv) > 2 and sys.argv[1] == "--app-dir":
        # 하위 기능 프로세스도 같은 폴더를 쓰도록 환경 변수로 넘긴다
        # 도구 모듈은 import될 때 app_dir()을 읽으므로 tool_main보다 먼저 설정해야 한다
        os.environ["LAPTIMER_APP_DIR"] = os.path.abspath(sys.argv[2])
        del sys.argv[1:3]
    if len(sys.argv) > 1 and sys.argv[1] in TOOLS:
        run_tool(sys.argv[1], sys.argv[2:])
    else:
        from laptimer.launcher import Launcher
        Launcher().run()


if __name__ == "__main__":
    main()

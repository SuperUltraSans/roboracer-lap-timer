"""프로그램 폴더와 런처 연동.

런처는 계측을 별도 프로세스로 띄우고 표준 입력을 막아 둔다. 그래서 실행 중인 계측에 말을 걸 때는
환경 변수로 알려 준 파일을 쓴다(중지 요청 LAPTIMER_STOP_FILE, 팀 이름 LAPTIMER_TEAM_FILE).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def source_root() -> Path:
    """소스(app.py 등)가 있는 프로젝트 폴더."""
    return Path(__file__).resolve().parents[1]


def app_dir() -> Path:
    """설정·기준 영상·세션을 두는 폴더.

    LAPTIMER_APP_DIR 환경 변수(app.py --app-dir로 지정)가 있으면 그 폴더,
    exe로 실행하면 exe가 있는 폴더, 아니면 프로젝트 폴더.
    """
    if os.environ.get("LAPTIMER_APP_DIR"):
        return Path(os.environ["LAPTIMER_APP_DIR"]).resolve()
    if getattr(sys, "frozen", False):  # PyInstaller로 묶은 exe에는 sys.frozen이 있다
        return Path(sys.executable).resolve().parent
    return source_root()


def stop_requested() -> bool:
    """런처의 [중지] 버튼이 만든 파일이 있으면 True. 녹화 파일을 정상적으로 닫고 끝내기 위함."""
    f = os.environ.get("LAPTIMER_STOP_FILE")
    return bool(f) and os.path.exists(f)


def team_request() -> str | None:
    """런처 '팀 이름' 칸의 지금 값(런처가 LAPTIMER_TEAM_FILE에 써 둔다). 런처 없이 실행했으면 None."""
    f = os.environ.get("LAPTIMER_TEAM_FILE")
    if not f:
        return None
    try:
        return " ".join(Path(f).read_text(encoding="utf-8").split())  # 줄바꿈과 겹친 공백을 정리한다
    except OSError:  # 아직 쓰지 않았으면 빈 이름
        return ""

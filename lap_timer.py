"""RoboRacer 예선 랩타임 계측 — 웹캠으로 출발선 테이프의 가림을 감지한다.

프레임 하나의 흐름: 카메라 → LineDetector(샘플점별 가림 판정) → LapTimer(통과·랩 계산) → Session(저장) → 화면·키 입력.
캡처는 따로 도는 스레드가 큐에 쌓으므로 화면을 그리느라 잠깐 늦어도 프레임을 잃지 않는다.
통과 시각은 판정이 확정된 때가 아니라 선이 처음 가려진 프레임의 카메라 타임스탬프다.
먼저 calibrate.py로 설정(config.json)과 기준 영상을 만들어 두어야 한다.

실시간 계측:  python lap_timer.py
녹화 재생:    python lap_timer.py --config sessions/<세션>/config.json --video sessions/<세션>/video.avi
                                  --frames-csv sessions/<세션>/frames.csv
경기장 큰 화면:  python lap_timer.py --public-screen   (Win+P '확장'으로 연결한 두 번째 모니터에 관람용 화면)
중계용 웹 페이지: python lap_timer.py --web --team "팀 이름"   (같은 네트워크의 브라우저로 http://노트북주소:8080)

키: q 종료 | n 세션 기록 시작/종료 | t 예선 타이머 | r 선 다시 맞추기(카메라가 밀렸을 때) | e 선 직접 옮기기
    | [ ] 차분 임계값 -/+5 | x 마지막 통과 무효 | s 화면 저장
    | f 전체화면 | b 큰 화면 열기/닫기(실시간) | p 일시정지(재생 모드)
"""
from __future__ import annotations

import argparse
import shutil
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import laptimer  # noqa: F401  cv2보다 먼저 (MSMF 설정)
import cv2
import numpy as np

from laptimer import ui
from laptimer.camera import CameraError, FileSource, LiveSource, open_camera
from laptimer.config import Config
from laptimer.detector import DIFF_THRESHOLD_MAX, LineDetector
from laptimer.geometry import ShiftMonitor, build_layout
from laptimer.realign import AlignError, Alignment, draw_handles, realign
from laptimer.monitors import monitor_at, second_monitor
from laptimer.paths import app_dir, stop_requested, team_request
from laptimer.recorder import Session, event_text, safe_name, summary_text
from laptimer.timing import LapTimer, QualifyingClock, State, format_time, kst
from laptimer.web import LiveServer, run_state

ROOT = app_dir()
WIN = "RoboRacer lap timer"
PUBLIC_WIN = "RoboRacer lap timer - big screen"
PUBLIC_H = 720           # 관람용 화면은 이 높이로 그린 뒤 모니터 크기로 늘려 보여 준다(멀리서도 글자가 크게 보이게)
PUBLIC_INTERVAL = 1 / 30  # 관람용 화면은 초당 30장 (재생 모드에서 매 프레임 두 창을 다 그리면 실시간을 못 따라감)
PUBLIC_CHECK_S = 1.0     # 큰 화면(두 번째 모니터) 연결·분리 확인 주기
WEB_INTERVAL = 0.2       # 중계용 웹 페이지에 넘길 상태를 만드는 주기(브라우저는 0.25초마다 가져감)
PANEL_W = 380            # 오른쪽 랩 패널 폭(px). 창을 키워도 고정이고 남는 공간은 영상·시간 쪽으로 간다
HELP_H = 76              # 하단(키 안내 + 서울 시간 | 예선 타이머) 최소 높이. 창을 키우면 남는 높이만큼 커진다
KEYS_HELP = ("q quit | n session REC start/stop | t qualifying start/stop | r re-align line | e move line | "
             "[ ] diff threshold | x void last crossing | s screenshot | f fullscreen | b big screen")
KEYS_HELP_SHORT = "q quit | n REC | t qualifying | r re-align | e move line | [ ] thr | x void | s shot | f full | b big"
THRESHOLD_STEP = 5.0     # [ ] 한 번에 바꾸는 차분 임계값(보정 확인 화면과 같음)
REC_CONFIRM_S = 3.0      # REC STOP은 이 시간 안에 한 번 더 눌러야 기록이 끝난다
ALIGN_FRAMES = 25        # 선 다시 맞추기(r·e)에 쓸 프레임 수. ALIGN_EVERY 간격으로 모아(60 fps에서 약 1.2초)
ALIGN_EVERY = 3          # 지나가는 차·사람이 중앙값에 남지 않게 한다
EDIT_GRAB_PX = 16        # 선 직접 옮기기(e)에서 점을 잡는 거리(화면 px)
LAP_SCROLL_STEP = 2      # 마우스 휠 한 칸에 넘길 랩 수
SHIFT_CHECK_S = 5.0      # 카메라 이동 확인 주기
# 가는 테이프는 카메라가 2~3 px만 밀려도 샘플이 벗어나므로, 그보다 작은 이동에서 미리 알린다
SHIFT_WARN_PX = 1.5      # 이만큼 이상 밀린 것이 두 번 연속 나오면 경고


def run(cfg: Config, cfg_path: Path, source, *, display: bool = True, record: bool = True,
        out_root: Path | None = None, display_scale: float | None = None, realtime: bool = False,
        session_name: str | None = None, duration: float | None = None, public: bool = False,
        auto_start: bool | None = None, team: str = "", web_port: int | None = None) -> Path | None:
    """계측 루프. 마지막 세션 폴더를 돌려준다(기록을 한 번도 시작하지 않았으면 None).

    실시간 계측은 대기(STANDBY)로 시작해 화면만 보여 주고, REC START 버튼(또는 n)을 눌러야
    세션 폴더를 만들어 통과·랩·영상을 저장한다. 기록을 시작한 순간이 통과 #1(첫 랩 출발)이고 그 뒤
    lockout_s 동안 잠근다(LapTimer start_lap). 녹화본 재생도 기본은 저장하지 않지만 판정·랩은
    보여 준다(REC START를 누르면 그때부터 저장). 화면 없는 실행은 누를 버튼이 없으니 바로 기록한다
    (auto_start로 바꿀 수 있음).
    display_scale이 None이면 창이 화면에 들어가도록 영상 부분 배율을 자동으로 정한다.
    duration(초)을 주면 그 시간 뒤 종료.
    public이면 경기장 큰 화면(두 번째 모니터)에 관람용 화면을 전체화면으로 함께 띄운다. 실시간 계측은
    b 키로 언제든 열고 닫을 수 있고, 큰 화면을 꽂으면 그리로 띄우고 뽑으면 닫는다(watch_public).
    team은 다음 REC START에 붙일 팀 이름. 런처 '팀 이름' 칸(LAPTIMER_TEAM_FILE)이 바뀌면 그 값을 따른다.
    세션 폴더는 '팀이름-시각'. web_port를 주면(실시간만) 중계용 웹 페이지를 띄운다(0이면 빈 포트).

    함수 구조: 준비 → 실행 중 상태 → 내부 함수(nonlocal로 상태를 함께 씀) → 창 열기 → 프레임 루프 → 정리.
    """
    # ------------------------------------------------------------ 준비: 기준 영상과 판정기
    info = source.info
    w, h = info.width, info.height
    ref_path = cfg.reference_path(cfg_path)
    reference = cv2.imread(str(ref_path))
    if reference is None:
        raise SystemExit(f"기준 영상이 없습니다: {ref_path}\n먼저 calibrate.py 로 보정하세요.")
    # 선 좌표는 영상 픽셀 기준이라 해상도가 다르면 샘플점이 테이프에서 벗어난다
    if reference.shape[:2] != (h, w):
        raise SystemExit(f"기준 영상 해상도 {reference.shape[1]}x{reference.shape[0]}가 "
                         f"영상 {w}x{h}와 다릅니다. calibrate.py 로 다시 보정하세요.")
    layout = build_layout(cfg.line, (w, h))
    detector = LineDetector(layout, cfg.color, cfg.diff, cfg.decision, reference)
    # 지금 선 좌표를 찍은 기준 영상과 비교한다(r로 기준 영상만 새로 잡으면 선 좌표는 그대로이므로 기준을 바꾸지 않고,
    # 카메라가 밀려 선을 옮기면 그때의 영상으로 바꾼다)
    shift_monitor = ShiftMonitor(reference, layout)
    line_points = [list(map(float, p)) for p in cfg.line.points]
    align_base = reference           # line_points를 찍은 기준 영상(다시 맞출 때 이동량을 재는 기준)
    out_root = out_root or _resolve(cfg.record.out_dir)
    is_file = isinstance(source, FileSource)

    def new_session(name: str | None, team_name: str):
        """세션 폴더를 만들어 (Session, 새 LapTimer)를 돌려준다. 카메라·타임스탬프 정보는 기록 검증에 필요해 로그 앞에 남긴다."""
        s = Session(out_root, cfg, cfg_path, asdict(info), (w, h), info.fps, record, name, team_name)
        s.log(f"카메라: {info.name} [{info.model}] {w}x{h} {info.fourcc} 드라이버 {info.fps:.2f} fps, "
              f"타임스탬프={info.ts_source}, 제어={info.controls}")
        if not is_file and info.fps and info.fps + 0.5 < cfg.camera.fps:
            s.log(f"[경고] 요청 {cfg.camera.fps:g} fps 대신 {info.fps:.2f} fps로 열렸습니다")
        if info.ts_source == "host":
            s.log("[경고] 드라이버 프레임 타임스탬프를 쓸 수 없어 호스트 수신 시각을 사용합니다")
        if not is_file:
            s.log("원본 녹화: 켬 → video.avi" if record else
                  "[경고] 원본 녹화: 꺼짐 (--no-record) — 이 세션은 녹화본 재생 판정을 할 수 없습니다")
        return s, LapTimer(cfg.decision, cfg.timing, start_lap=True)  # 기록 시작 = 첫 랩 출발

    # ------------------------------------------------------------ 실행 중 상태 (아래 내부 함수들이 함께 쓴다)
    session: Session | None = None
    # 실시간 대기 중에는 갱신하지 않는 빈 타이머(화면용). 재생은 이 타이머로 판정하며, 녹화본의 첫 장면이
    # 그 세션의 기록 시작이므로 똑같이 첫 프레임을 첫 랩 출발로 잡는다
    timer = LapTimer(cfg.decision, cfg.timing, start_lap=True)
    if auto_start is None:
        auto_start = not display
    # 재생은 저장하지 않을 때도 판정 결과를 보려는 것이므로 대기 중에도 통과·랩을 센다(저장만 안 함).
    # 실시간 대기는 연습 차량 여러 대가 도는 중이라 세지 않는다
    judge_in_standby = is_file
    session_t0: float | None = None
    rec_confirm_until: float | None = None
    last_dir: Path | None = None
    closing: list[threading.Thread] = []
    interval = 1.0 / info.fps if info.fps and info.fps > 0 else None  # 드롭 추정의 기준 간격(초)
    prev = None                      # (frame, det)
    # 통과는 confirm_frames 뒤에 확정되므로, 스냅샷용으로 최근 프레임을 들고 있는다
    history: deque = deque(maxlen=max(1, cfg.decision.confirm_frames) + 2)
    t0 = wall0 = host0 = None        # 첫 프레임의 카메라 타임스탬프·벽시계·호스트 시각(루프에서 채움)
    fps_win: deque[float] = deque(maxlen=400)  # 실측 fps를 잴 최근 타임스탬프(60 fps에서 약 6.7초 분량)
    drops_total = drops_pending = 0  # pending은 아직 로그에 쓰지 않은 드롭 수(1초마다 묶어서 쓴다)
    last_drop_t = -1e9
    last_drop_log = time.perf_counter()
    last_flush = time.perf_counter()
    last_display = last_public = last_public_check = 0.0
    flash: tuple[str, float] | None = None  # 통과·랩·예선 종료 알림(글자, 끝 시각, 색). 관람용 화면에도 나온다
    idle_since: float | None = None  # 판정 중 IDLE에 머물기 시작한 시각. 오래되면 NOT ARMED 경고를 띄운다
    recapture: list[np.ndarray] | None = None  # 선 다시 맞추기용으로 모으는 프레임
    recapture_tick = 0
    manual_pts: list | None = None   # e로 옮긴 점(r 자동 맞추기면 None)
    aligning = False                 # 다시 맞추기 계산 중(따로 도는 스레드)
    align_result: list = []          # 그 스레드가 넣는 (손으로 옮겼는지, Alignment 또는 AlignError)
    backed_up = False                # 이번 실행에서 다시 맞추기 전 설정을 백업했는지
    edit_pts: list | None = None     # e: 계측 창에서 옮기는 중인 점(None이면 옮기기 모드 아님)
    op_note: tuple[str, float, tuple] | None = None  # 계측 창에만 띄우는 알림(글자, 끝 시각, 색)
    masked_prev: list[int] = []      # 직전 프레임의 판정 제외 샘플. 바뀔 때만 로그에 남긴다
    next_shift_check = None
    shift_hits = 0                   # 밀린 것으로 연속해서 잰 횟수
    camera_moved: tuple[float, float] | None = None  # 마지막으로 경고한 이동량(dx, dy). 되돌아오면 None
    paused = False
    frame = det = None

    win_size = (0, 0)                # 창 기본 크기(창 열기에서 정함). 실제 크기는 그릴 때마다 window_size()로 읽는다
    fullscreen = False
    # 랩 목록 스크롤(최신에서 몇 줄 내려 보는지)과 예선 타이머·REC 버튼 위치·클릭
    # 마우스 콜백이 nonlocal 없이 값을 주고받게 dict로 둔다. video는 (왼쪽 여백 px, 영상 배율), drag는 끄는 점 번호
    view = {"scroll": 0, "laps": 0, "button": None, "press": False, "rec_button": None, "rec_press": False,
            "public_toggle": False, "video": (0, 1.0), "drag": None}
    last_draw = None                 # 일시정지 중 다시 그릴 render 인자 (frame, layout, det, timer, info_lines, alerts)
    qualifying = QualifyingClock(cfg.timing.qualifying_s)
    next_team = team                 # 다음 REC START에 붙일 팀 이름
    web: LiveServer | None = None
    last_web = 0.0

    # ------------------------------------------------------------ 세션 기록
    def log(message: str) -> None:
        """기록 중이면 세션 events.log에도 남기고, 대기 중이면 출력만 한다."""
        if session is not None:
            session.log(message)
        else:
            print(f"{datetime.now().isoformat(timespec='milliseconds')}  {message}", flush=True)

    def refresh_team() -> None:
        """런처 '팀 이름' 칸이 바뀌었으면 다음 세션의 팀 이름으로 받는다."""
        nonlocal next_team
        req = team_request()
        if req is not None and req != next_team:
            next_team = req
            log(f"[team] 다음 기록 팀: {next_team or '(없음)'}"
                + (" (기록 중인 세션은 그대로, 다음 REC START부터 적용)" if session is not None else ""))

    def start_session(t: float, name: str | None = None) -> None:
        """세션을 시작한다. 타이머를 새로 만들므로 다음으로 판정하는 프레임이 통과 #1(첫 랩 출발)이 된다."""
        nonlocal session, timer, session_t0, rec_confirm_until, idle_since, flash, last_dir
        refresh_team()  # 이름을 적자마자 REC START를 눌러도 반영되게
        if name is None:
            stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
            name = f"{safe_name(next_team)}-{stamp}" if safe_name(next_team) else stamp
            if is_file:  # 재생 세션은 실제 계측 세션과 구분되게
                name = "replay_" + name
        session, timer = new_session(name, next_team)
        session_t0, rec_confirm_until, idle_since, flash = t, None, None, None
        last_dir = session.dir
        timer.time_up_t = qualifying.end_t  # 예선이 이미 돌고 있으면(재생에서 t 뒤에 n) 새 타이머에도 넘긴다
        view.update(scroll=0, laps=0)

    def stop_session() -> None:
        """세션을 끝내고 대기로 돌아간다. 예선 타이머도 함께 초기화한다."""
        nonlocal session, timer, session_t0, rec_confirm_until, idle_since, flash
        s, tm = session, timer
        s.log("[session] 세션 기록 종료 → 대기(저장 안 함)")
        session, timer = None, LapTimer(cfg.decision, cfg.timing, start_lap=True)
        session_t0, rec_confirm_until, idle_since, flash = None, None, None, None
        qualifying.reset()
        view.update(scroll=0, laps=0)
        # 남은 영상 인코딩을 기다리는 동안 계측 루프가 멈추지 않게 따로 닫는다
        th = threading.Thread(target=finish_session, args=(s, tm))
        th.start()
        closing.append(th)

    def press_session(t: float) -> None:
        """REC 버튼·n 키: 대기면 기록 시작, 기록 중이면 3초 안에 한 번 더 눌러야 끝낸다."""
        nonlocal rec_confirm_until
        if session is None:
            start_session(t)
        elif rec_confirm_until is not None and t <= rec_confirm_until:
            stop_session()
        else:
            rec_confirm_until = t + REC_CONFIRM_S
            log(f"[session] 기록을 끝내려면 {REC_CONFIRM_S:g}초 안에 다시 누르세요")

    def rec_state(t: float) -> str:
        """REC 버튼에 보여 줄 상태(ui.REC_BUTTON의 키)."""
        if session is None:
            return "preview" if judge_in_standby else "standby"
        return "confirm" if rec_confirm_until is not None and t <= rec_confirm_until else "recording"

    # ------------------------------------------------------------ 마우스·버튼·예선 타이머
    def on_mouse(event, x, y, flags, _):
        """계측 창 마우스 콜백. 점 끌기와 휠은 바로 반영하고, 버튼은 표시만 남겨 루프가 처리하게 한다."""
        ox, scale = view["video"]
        if edit_pts is not None:  # e: 선 직접 옮기기 — 점을 끌어 옮긴다(버튼 클릭은 그대로)
            ix, iy = (x - ox) / scale, y / scale  # 창 좌표 → 영상 좌표(영상은 창 맨 위에 붙어 y 여백이 없다)
            if event == cv2.EVENT_LBUTTONDOWN:
                near = min(range(len(edit_pts)), key=lambda i: np.hypot(edit_pts[i][0] - ix, edit_pts[i][1] - iy))
                if np.hypot(edit_pts[near][0] - ix, edit_pts[near][1] - iy) * scale <= EDIT_GRAB_PX:
                    view["drag"] = near
                    return
            elif event == cv2.EVENT_MOUSEMOVE and view["drag"] is not None:
                edit_pts[view["drag"]] = [float(np.clip(ix, 0, w - 1)), float(np.clip(iy, 0, h - 1))]
                return
            elif event == cv2.EVENT_LBUTTONUP:
                view["drag"] = None
        if event == cv2.EVENT_MOUSEWHEEL:
            step = -LAP_SCROLL_STEP if ui.wheel_delta(flags) > 0 else LAP_SCROLL_STEP
            view["scroll"] = max(0, view["scroll"] + step)
        elif event == cv2.EVENT_LBUTTONDOWN:
            # 버튼은 계측 루프에서 프레임 시각으로 처리한다
            for rect, flag in ((view["button"], "press"), (view["rec_button"], "rec_press")):
                if rect is not None and rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]:
                    view[flag] = True

    def handle_buttons(t: float) -> None:
        """마우스 콜백이 남긴 버튼 표시를 프레임 시각 t로 처리한다."""
        if view["rec_press"]:
            view["rec_press"] = False
            press_session(t)
        if view["press"]:
            view["press"] = False
            press_qualifying(t)

    def press_qualifying(t: float) -> None:
        """t 키·예선 버튼: 예선 타이머를 시작하거나 중지한다(중지는 3초 안에 두 번 눌러야 한다)."""
        if session is None and not is_file and qualifying.state(t) == "ready":
            start_session(t)  # 실시간은 예선을 시작하면 기록도 함께 시작(기록 없이 예선을 치르는 일을 막음)
        action = qualifying.press(t)
        mmss = f"{int(qualifying.duration) // 60}:{int(qualifying.duration) % 60:02d}"
        log({"start": f"[qualifying] 예선 타이머 시작 ({mmss}) t={t:.6f}",
             "confirm": "[qualifying] 중지하려면 3초 안에 다시 누르세요",
             "stop": f"[qualifying] 예선 타이머 중지·초기화 t={t:.6f}",
             "reset": "[qualifying] 예선 타이머 초기화"}[action])
        timer.time_up_t = qualifying.end_t  # 종료 시각은 press 뒤에야 정해진다(시간 초과 랩의 T 표시에 쓰임)
        if session is not None:
            session.write_results(timer)

    def qualifying_view(t: float) -> tuple[str, float, bool]:
        """render에 넘길 예선 타이머 값: (상태, 남은 초, 중지 확인을 기다리는 중인지)."""
        return qualifying.state(t), qualifying.remaining(t), qualifying.confirming(t)

    def note(text: str, t: float, color=ui.NOTE_OK, secs: float = 5.0) -> None:
        """계측 창에만 띄울 알림을 t부터 secs초 동안 걸어 둔다."""
        nonlocal op_note
        op_note = (text, t + secs, color)

    # ------------------------------------------------------------ 선 다시 맞추기·임계값 조정
    def start_realign(t: float, manual: list | None = None) -> None:
        """r(manual=None): 카메라 이동량만큼 선을 옮기고 기준 영상을 새로 잡는다. e+ENTER: 옮긴 점으로 맞춘다.
        계측은 그동안 지금 선으로 계속하고, 계산이 끝나면 판정을 바꿔 끼운다."""
        nonlocal recapture, recapture_tick, manual_pts
        if recapture is not None or aligning:
            note("RE-ALIGN already running - wait", t, ui.NOTE_WARN, 2.0)
            return
        recapture, recapture_tick, manual_pts = [], 0, manual
        log("[realign] " + ("옮긴 위치로 선을 맞춥니다" if manual else
                            "선 다시 맞추기: 1초쯤 영상을 모아 카메라 이동량을 재고 기준 영상을 새로 잡습니다"))

    def change_threshold(step: float, t: float) -> None:
        """[ ] 키: 차분 임계값을 바로 바꾼다(판정기가 cfg.diff를 그대로 보므로 다음 프레임부터 적용).
        실시간 계측이면 다음 계측도 그 값으로 하도록 설정에 저장하고, 녹화본 재생이면 화면에서만 바꾼다."""
        old = cfg.diff.threshold
        cfg.diff.threshold = max(5.0, round(old + step, 1))
        saved = ""
        if not is_file:
            save_threshold(cfg_path, cfg.diff.threshold)
            saved = f" → {cfg_path.name} 저장"
        log(f"[threshold] 차분 임계값 {old:g} → {cfg.diff.threshold:g}{saved}"
            + (" (80 초과: 어두운 차를 놓칠 수 있음)" if cfg.diff.threshold > DIFF_THRESHOLD_MAX else ""))
        high = cfg.diff.threshold > DIFF_THRESHOLD_MAX
        note(f"DIFF THRESHOLD {old:g} -> {cfg.diff.threshold:g}" + (" (TOO HIGH - dark cars missed)" if high else ""),
             t, ui.NOTE_ERROR if high else ui.NOTE_OK, 3.0)

    def run_realign(frames: list[np.ndarray], manual: list | None, points: list, base: np.ndarray) -> None:
        """따로 도는 스레드에서 계산해 결과를 align_result에 넣는다. 적용은 계측 루프가 프레임 사이에 한다."""
        try:
            align_result.append((manual is not None, realign(cfg, points, base, frames, manual)))
        except AlignError as e:
            align_result.append((manual is not None, e))

    def apply_alignment(manual: bool, a: Alignment | AlignError, t: float) -> None:
        """다시 맞추기 결과를 계측에 바꿔 끼운다(계측 루프에서 프레임 사이에 부른다)."""
        nonlocal aligning, layout, detector, shift_monitor, line_points, align_base, camera_moved, shift_hits, \
            next_shift_check, masked_prev, idle_since, edit_pts, backed_up
        aligning = False
        if isinstance(a, AlignError):  # edit_pts는 남겨 점을 다시 옮겨 시도할 수 있게 한다
            log(f"[realign] 실패: {a}")
            note(f"RE-ALIGN FAILED: {a.en}", t, ui.NOTE_ERROR, 8.0)
            return
        layout = a.layout
        detector = LineDetector(layout, cfg.color, cfg.diff, cfg.decision, a.reference)
        # 옛 선으로 낸 판정이 통과 스냅샷에 섞이지 않게 비우고, 제외 샘플 기록과 IDLE 경과도 새로 시작한다
        history.clear()
        masked_prev, idle_since = [], None
        timer.rearm()
        # 이 시각부터 판정 기준이 바뀌므로, 나중에 확인할 수 있게 세션에 기준 영상을 남긴다
        stamp = f"{datetime.now():%H%M%S}"
        if session is not None:
            session.save_image(f"reference_{stamp}.png", a.reference)
        # 선이 그대로면 이동량 기준(align_base·shift_monitor)과 설정 파일은 건드리지 않는다
        if not a.moved:
            log(f"[realign] 카메라는 그대로(dx {a.dx:+.1f}, dy {a.dy:+.1f} px) → 기준 영상만 새로 잡음"
                + (f" → reference_{stamp}.png" if session is not None else ""))
            note("NEW REFERENCE CAPTURED (camera not moved)", t)
            return
        old = line_points
        # cfg까지 바꿔야 다음 세션 폴더의 config.json에 새 좌표가 들어간다
        line_points, align_base, cfg.line.points = a.points, a.reference, a.points
        shift_monitor = ShiftMonitor(a.reference, layout)
        camera_moved, shift_hits, next_shift_check, edit_pts = None, 0, None, None
        how = "손으로 옮긴 위치" if manual else f"카메라 이동 dx {a.dx:+.1f}, dy {a.dy:+.1f} px"
        pts = lambda ps: " ".join(f"({p[0]:.1f},{p[1]:.1f})" for p in ps)  # noqa: E731
        saved = ""
        if not is_file:  # 다음 계측도 새 위치로 하도록 설정에 저장(재생 판정은 화면에서만 바꿈)
            saved = " → " + save_alignment(cfg_path, a.points, a.reference, backup=not backed_up)
            backed_up = True
        log(f"[realign] {how}에 맞춰 선을 옮기고 테이프에 맞춤: {pts(old)} → {pts(a.points)}, "
            f"테이프 위 샘플 {a.on_tape * 100:.0f}%{saved}")
        note(("LINE MOVED (manual)" if manual else f"LINE RE-ALIGNED dx {a.dx:+.1f} dy {a.dy:+.1f} px")
             + " - timing continues", t)

    # ------------------------------------------------------------ 패널·웹에 넘길 값
    def team_label(public_view: bool = False) -> tuple[str, tuple] | None:
        """패널 제목 자리의 팀 이름. 계측 창은 대기 중이면 다음 팀, 관람용은 기록 중인 팀만."""
        if session is not None:
            if public_view:
                return (session.team, ui.WHITE) if session.team else None
            return (f"TEAM  {session.team}", ui.WHITE) if session.team else ("TEAM  (no name)", ui.ORANGE)
        if public_view:
            return None
        return (f"NEXT  {next_team}", ui.WHITE) if next_team else ("NEXT TEAM  - (launcher)", ui.ORANGE)

    def publish_web(t: float, wall: float) -> None:
        """중계용 웹 페이지에 지금 경기의 상태를 넘긴다. 대기 중이면 다음 팀만(기록은 비움)."""
        q_state, q_left, _ = qualifying_view(t)
        web.publish({"wall": wall, "rec": rec_state(t), "team": session.team if session else None,
                     "session": session.dir.name if session else None, "next_team": next_team,
                     "run": run_state(timer, t) if session is not None else None,
                     "qualifying": {"state": q_state, "remaining": q_left, "duration": qualifying.duration}})

    # ------------------------------------------------------------ 관람용 화면
    # public_wanted·public_shown·public_mon은 아래 창 열기에서 정한다
    def on_public_mouse(event, x, y, flags, _):
        """관람용 창을 더블클릭하면 전체화면 전환을 루프에 맡긴다."""
        if event == cv2.EVENT_LBUTTONDBLCLK:
            view["public_toggle"] = True

    def show_public(fr, d, notice, t: float) -> None:
        """관람용 화면: 영상·랩·서울 시간·예선 타이머만. 키 안내·버튼·기술 정보·운영자 경고는 뺀다."""
        nonlocal public_wanted, public_shown
        if cv2.getWindowProperty(PUBLIC_WIN, cv2.WND_PROP_VISIBLE) < 1:
            public_wanted = public_shown = False
            log("관람용 화면 창이 닫혀 더 이상 그리지 않습니다 (b 키로 다시 열기)")
            return
        if view["public_toggle"]:
            view["public_toggle"] = False
            log(f"관람용 화면 전체화면 {'켬' if toggle_public_fullscreen() else '끔'}")
        # scroll 0: 관람용은 언제나 최신 랩을 보여 준다
        img, *_ = render(fr, layout, d, timer, [], notice, public_size(), 0, qualifying_view(t), rec_state(t),
                         public=True, team=team_label(public_view=True))
        cv2.imshow(PUBLIC_WIN, img)

    def open_public(mon) -> None:
        """관람용 창을 모니터 mon에 띄우고, 키 입력 포커스는 계측 창으로 되돌린다."""
        nonlocal public_shown
        log(open_public_window(mon))
        cv2.setMouseCallback(PUBLIC_WIN, on_public_mouse)
        public_shown = True
        if display and cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) >= 1:
            ui.focus_window(WIN)  # 새 창이 포커스를 가져가도 키·마우스는 계속 계측 창에서

    def close_public(message: str) -> None:
        """관람용 창이 떠 있으면 닫고 사유를 로그에 남긴다."""
        nonlocal public_shown
        if public_shown:
            cv2.destroyWindow(PUBLIC_WIN)
            public_shown = False
        log(message)

    def press_public() -> None:
        """b 키: 관람용 화면 열기/닫기 (③ 계측 시작 때 큰 화면을 켜지 않았거나 창을 닫았을 때)."""
        nonlocal public_wanted, public_mon
        if public_shown:
            public_wanted = False
            close_public("관람용 화면 닫음 (b 키로 다시 열기)")
        else:
            public_wanted, public_mon = True, second_monitor()
            open_public(public_mon)

    def watch_public() -> None:
        """실시간 계측: 큰 화면을 꽂으면 관람용 화면을 그리로 띄우고(이미 떠 있으면 옮기고),
        뽑히면 노트북 화면(계측 창)을 덮지 않게 닫는다."""
        nonlocal public_mon
        mon = second_monitor()
        if mon == public_mon:
            return
        public_mon = mon
        if mon is None:
            if public_shown:
                close_public("[경고] 큰 화면(두 번째 모니터) 연결이 끊겨 관람용 화면을 닫았습니다. "
                             "다시 연결하면 자동으로 다시 띄웁니다")
        elif public_wanted:
            open_public(mon)

    # ------------------------------------------------------------ 창 열기·웹 서버
    public_mon = second_monitor() if display else None
    # 큰 화면이 연결되면 띄울지. 실시간 계측은 시작할 때 모니터가 없었으면 나중에 꽂아도 띄운다
    # (런처를 켠 뒤에 꽂아 '큰 화면 띄우기'가 꺼진 채 시작한 경우). 모니터가 있는데 끄고 시작했거나
    # b·창 닫기로 닫았으면 띄우지 않는다
    public_wanted = display and (public or (not is_file and public_mon is None))
    public_shown = False
    if public and display:
        # 계측 창보다 먼저 만들어, 계측 창이 마지막에 키 입력 포커스를 갖게 한다
        open_public(public_mon)
    if display:
        strip_h = ui.strip_panel_height(layout, w)
        if display_scale is None:
            display_scale = ui.fit_scale(w, h + strip_h, fixed_w=PANEL_W, fixed_h=ui.state_bar_height(w) + HELP_H)
        win_size = (int(w * display_scale) + PANEL_W,
                    int(h * display_scale) + strip_h + ui.state_bar_height(int(w * display_scale)) + HELP_H)
        log(f"화면 {win_size[0]}x{win_size[1]} (영상 배율 {display_scale:.2f}). "
            "창을 키우거나 f로 전체화면을 켜면 남는 공간에 시간이 크게 나옴")
        # 크기 조절 가능한 창. 매번 창 크기에 맞춰 다시 그리므로 늘어나거나 찌그러지지 않는다
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WIN, *win_size)
        cv2.moveWindow(WIN, 0, 0)
        ui.disable_ime(WIN)
        cv2.setMouseCallback(WIN, on_mouse)
    refresh_team()
    if web_port is not None and not is_file:
        try:
            web = LiveServer(web_port)
        except OSError as e:
            log(f"[경고] 중계용 웹 페이지를 열지 못했습니다: {e}")
        else:
            web_url = web.urls()[0]
            log(f"중계용 웹 페이지: {'  '.join(web.urls())}  (같은 와이파이·네트워크의 브라우저로 여세요)")
    # ------------------------------------------------------------ 프레임 루프
    try:
        while True:
            # ---------------------------------------------------- 일시정지(재생 모드)
            if paused:
                # 일시정지 중에도 휠 스크롤·버튼·창 크기 변경이 보이도록 마지막 화면을 다시 그린다
                if last_draw is not None:
                    t = last_draw[0].t
                    handle_buttons(t)
                    last_draw = (*last_draw[:3], timer, *last_draw[4:])  # 기록 시작·종료로 타이머가 바뀌었을 수 있음
                    canvas, view["scroll"], view["button"], view["rec_button"], view["video"] = render(
                        *last_draw, window_size(win_size), view["scroll"], qualifying_view(t), rec_state(t),
                        team=team_label())
                    cv2.imshow(WIN, canvas)
                    if public_shown:
                        show_public(last_draw[0], last_draw[2], [], t)
                # 여기서 받는 키는 아래가 전부다. x·r·e·s·f·b는 일시정지 중에 무시된다
                key = ui.read_key(30)
                if key == ord("p"):
                    paused = False
                elif key == ord("t") and last_draw is not None:
                    press_qualifying(last_draw[0].t)
                elif key == ord("n") and last_draw is not None:
                    press_session(last_draw[0].t)
                elif key in (ord("["), ord("]")) and last_draw is not None:
                    change_threshold(THRESHOLD_STEP if key == ord("]") else -THRESHOLD_STEP, last_draw[0].t)
                elif key in (ord("q"), 27):
                    break
                continue
            # ---------------------------------------------------- 프레임 읽기와 시간 기준
            # None이면 재생 끝 또는 카메라 끊김(2초 넘게 프레임이 없을 때)
            frame = source.read()
            if frame is None:
                if source.error:
                    log(f"[오류] {source.error}")
                break
            if t0 is None:  # 첫 프레임에서 한 번만: 시간 기준점을 잡고 시작 방식과 설정 문제를 알린다
                t0, wall0, host0 = frame.t, time.time(), time.perf_counter()
                if auto_start:
                    start_session(frame.t, session_name)
                elif judge_in_standby:
                    log("재생 판정: 통과·랩은 보여 주지만 저장하지 않습니다. "
                        "REC START 버튼(또는 n 키)을 누르면 그때부터 세션으로 저장합니다")
                else:
                    log("대기 중: 화면만 보여 주고 아무것도 저장하지 않습니다. "
                        "REC START 버튼(또는 n 키)을 누르면 세션 기록을 시작합니다 (예선 START를 눌러도 시작)")
                if not is_file:
                    log(f"캡처 스레드 우선순위 상향: {'성공' if source.priority_raised else '안 함/실패'}")
                if cfg.diff.enabled and cfg.diff.threshold > DIFF_THRESHOLD_MAX:
                    log(f"[경고] 차분 임계값 {cfg.diff.threshold:g}이 너무 높습니다(보통 40~60). 어두운 테이프 위를 "
                        "어두운 차가 지나면 못 잡습니다. 선 주변을 비우고 ② 출발선 보정을 다시 하세요")
                    note(f"DIFF THRESHOLD {cfg.diff.threshold:g} TOO HIGH - dark cars will be missed. Recalibrate",
                         frame.t, ui.NOTE_ERROR, 20.0)
            if duration is not None and frame.t - t0 >= duration:
                log(f"지정한 {duration:g}초가 지나 종료")
                break
            # 벽시계: 실시간은 시작 시각 + 카메라 타임스탬프 경과, 재생은 녹화 당시 값(frames.csv의 wall)
            wall = frame.wall if frame.wall is not None else wall0 + (frame.t - t0)
            frame.wall = wall  # 통과 스냅샷과 하단 시계가 frame.wall을 읽으므로 여기서 채운다
            if realtime and is_file:  # --realtime: 녹화 때의 간격에 맞춰 기다린다
                lag = (frame.t - t0) - (time.perf_counter() - host0)
                if lag > 0:
                    time.sleep(lag)

            # ---------------------------------------------------- 프레임 드롭 추정
            # 간격이 1.5배를 넘으면 사이 프레임을 잃은 것으로 본다(1.5배는 타임스탬프 흔들림을 세지 않는 여유).
            # 드롭 구간에서는 통과 시각 오차가 커지므로 frames.csv와 로그에 남긴다
            dt_ms, dropped = None, 0
            if prev is not None:
                dt = frame.t - prev[0].t
                dt_ms = dt * 1000
                if interval and dt > 1.5 * interval:
                    dropped = int(round(dt / interval)) - 1
                    drops_total += dropped
                    drops_pending += dropped
                    last_drop_t = frame.t
            fps_win.append(frame.t)

            # ---------------------------------------------------- 판정과 기록
            if align_result:  # 다시 맞추기 계산이 끝났으면 이 프레임부터 새 선·기준 영상으로 판정
                apply_alignment(*align_result.pop(), frame.t)
            det = detector.process(frame.image, frame.t)
            masked_now = np.flatnonzero(det.masked).tolist()
            if masked_now != masked_prev:
                log(f"[mask] {cfg.decision.stuck_s:g}초 넘게 계속 가려진 샘플 {masked_now}을 판정에서 제외"
                    " (카메라가 밀렸거나 덕트 밀림·테이프 오염 — r 키로 선 다시 맞추기)"
                    if masked_now else "[mask] 제외했던 샘플이 모두 다시 보임")
                masked_prev = masked_now
            history.append((frame, det))  # 통과 스냅샷이 이 프레임을 찾으므로 timer.update보다 먼저 넣는다
            events = []
            judging = session is not None or judge_in_standby
            if judging:  # 실시간 대기 중에는 통과·랩을 세지 않는다
                events = timer.update(frame.idx, frame.t, det, wall)
            if session is not None:
                # 재생 때는 rec_idx에 원본 영상 안의 프레임 번호를 남겨 바로 찾아볼 수 있게 한다
                rec_idx = session.write_frame(frame.image) if record else \
                    (frame.src_pos if frame.src_pos is not None else -1)
                session.log_frame(frame, rec_idx, dt_ms, dropped, det, timer.state.value, wall)

            # ---------------------------------------------------- 통과 처리
            for ev in events:
                log(event_text(ev))
                if ev.kind == "crossing":
                    if session is not None:
                        # 통과마다 결과 파일을 다시 써 도중에 꺼져도 기록이 남게 한다
                        session.write_results(timer)
                        session.save_image(f"crossing_{ev.crossing.n:03d}.jpg",
                                           crossing_snapshot(layout, history, ev.crossing))
                    flash = crossing_flash(timer, ev)

            # ---------------------------------------------------- 주기 작업 (호스트 시각 기준이라 재생 속도와 상관없다)
            now = time.perf_counter()
            if drops_pending and now - last_drop_log >= 1.0:
                log(f"[drop] 최근 프레임 누락 추정 {drops_pending}개 (누적 {drops_total})")
                drops_pending, last_drop_log = 0, now
            if now - last_flush >= 1.0:
                if session is not None:
                    session.flush()
                last_flush = now
                if stop_requested():
                    log("런처의 중지 요청으로 종료")
                    break
                refresh_team()
            if web is not None and now - last_web >= WEB_INTERVAL:
                last_web = now
                publish_web(frame.t, wall)

            # ---------------------------------------------------- 카메라 이동 감시
            if next_shift_check is None or frame.t >= next_shift_check:
                next_shift_check = frame.t + SHIFT_CHECK_S
                dx, dy, resp = shift_monitor.measure(frame.image)
                # 신뢰도 0.3 미만은 장면이 많이 바뀐 것이라 이동량을 믿지 않는다. 지나가는 차로 한 번 튄 값에
                # 속지 않게 두 번 연속일 때만 경고하고, 이미 경고한 이동은 1 px 넘게 더 달라져야 다시 알린다
                moved = resp >= 0.3 and np.hypot(dx, dy) >= SHIFT_WARN_PX
                shift_hits = shift_hits + 1 if moved else 0
                if shift_hits >= 2 and (camera_moved is None or np.hypot(dx - camera_moved[0],
                                                                          dy - camera_moved[1]) >= 1.0):
                    camera_moved = (dx, dy)
                    log(f"[경고] 카메라가 보정 때보다 dx {dx:+.1f}, dy {dy:+.1f} px 움직였습니다. "
                        "삼각대를 확인하고 ② 출발선 보정을 다시 하세요.")
                elif not moved and resp >= 0.3 and camera_moved is not None:
                    camera_moved = None
                    log("카메라 위치가 보정 때와 다시 일치합니다")

            # ---------------------------------------------------- 예선 종료, 다시 맞추기용 프레임 모으기
            if qualifying.poll_end(frame.t):
                log(f"[qualifying] 예선 시간 종료 t={qualifying.end_t:.6f} "
                    "(이후에 끝난 랩은 목록·laps.csv에 T로 표시)")
                flash = ("QUALIFYING TIME UP", frame.t + 3.0, ui.NOTE_ERROR)

            if recapture is not None:
                if recapture_tick % ALIGN_EVERY == 0:
                    recapture.append(frame.image)
                recapture_tick += 1
                if len(recapture) >= ALIGN_FRAMES:
                    # 720p 중앙값·이동량 계산은 1초 넘게 걸리므로 계측 루프를 막지 않게 따로 돌린다
                    aligning = True
                    threading.Thread(target=run_realign, args=(recapture, manual_pts, list(line_points), align_base),
                                     daemon=True).start()
                    recapture = None

            idle_since = (idle_since or frame.t) if judging and timer.state == State.IDLE else None
            prev = (frame, det)

            # 판정과 기록은 여기까지 모든 프레임에 끝났다. 아래는 화면을 그릴 프레임에만 한다.
            # 실시간은 초당 30번만 그려 판정이 밀리지 않게 하고, 재생은 매 프레임 그린다. 키 입력도 그릴 때만 읽는다
            if not display or (not is_file and now - last_display < 1 / 30):
                continue
            last_display = now
            # ---------------------------------------------------- 경고·알림 문구
            # 통과·랩·예선 종료 알림은 관람용 화면에도 띄우고, 나머지 경고는 계측 창에만
            notice = [(flash[0], flash[2])] if flash and frame.t < flash[1] else []
            alerts = []
            if session is None and not judge_in_standby:
                alerts.append(("STANDBY - not saving. Click REC START (or n) to start the session", ui.NOTE_WARN))
            elif session is None and frame.t - t0 < 5.0:
                alerts.append(("REPLAY - judging only, not saving. REC START (or n) saves from here", ui.NOTE_WARN))
            if edit_pts is not None:
                alerts.append(("MOVE LINE: drag both ends roughly near the tape, ENTER fits it, ESC cancel",
                               ui.NOTE_INFO))
            if recapture is not None or aligning:
                alerts.append(("RE-ALIGNING LINE... keep the line clear (about 2 s)", ui.NOTE_INFO))
            if op_note is not None and frame.t < op_note[1]:
                alerts.append((op_note[0], op_note[2]))
            if camera_moved is not None:
                alerts.append((f"CAMERA MOVED {camera_moved[0]:+.1f},{camera_moved[1]:+.1f} px - press r to re-align",
                               ui.NOTE_ERROR))
            alerts += notice
            # 선 가림 경고는 하나만 띄운다. 우선순위: 출발 대기 > 오래 가림 > ARMED 안 됨
            first = timer.crossings[0] if timer.crossings else None
            if first is not None and first.rec_start and not first.void and \
                    timer.occluded_since is not None and timer.occluded_since <= first.t:
                # 선 위에서 출발을 기다리는 중(가림·ARMED 경고 대신)
                alerts.append((f"CAR ON THE LINE - lap 1 running {format_time(frame.t - first.t)}", ui.NOTE_OK))
            elif timer.occluded_since is not None and \
                    frame.t - timer.occluded_since >= cfg.timing.long_occlusion_warn_s:
                alerts.append((f"LINE BLOCKED {frame.t - timer.occluded_since:.1f}s - check tripod / people",
                               ui.NOTE_ERROR))
            elif idle_since is not None and frame.t - idle_since > 2.0:
                alerts.append(("NOT ARMED - line not intact (press r to re-align, e to move the line)", ui.NOTE_WARN))
            if masked_prev:
                alerts.append((f"{len(masked_prev)} STUCK SAMPLES IGNORED (gray) - press r to re-align",
                               ui.NOTE_WARN))
            if frame.t - last_drop_t < 1.0:
                alerts.append((f"FRAME DROP (total {drops_total})", ui.NOTE_WARN))
            if session_t0 is not None and not record and not is_file and frame.t - session_t0 < 5.0:
                alerts.append(("NOT RECORDING - raw video is off (no replay later)", ui.NOTE_WARN))
            # ---------------------------------------------------- 패널 정보 줄
            fps_meas = (len(fps_win) - 1) / (fps_win[-1] - fps_win[0]) if len(fps_win) > 1 and \
                fps_win[-1] > fps_win[0] else 0.0
            info_lines = [
                (f"CAM {w}x{h} {info.backend}  drv {info.fps:.0f} fps", ui.GRAY),
                (f"MEASURED {fps_meas:.1f} fps  DROPS {drops_total}",
                 ui.GRAY if drops_total == 0 else ui.ORANGE),
                (f"TIMESTAMP {info.ts_source}", ui.GRAY if info.ts_source != "host" else ui.ORANGE),
                (f"LINE thr {cfg.diff.threshold:g}  min run {cfg.decision.min_run}",
                 ui.ORANGE if cfg.diff.threshold > DIFF_THRESHOLD_MAX else ui.GRAY),
                # 폴더 이름의 팀 이름(한글)은 이 글꼴로 못 그리므로 시각 부분만(팀 이름은 패널 제목에)
                (f"SESSION {session.dir.name.rsplit('-', 1)[-1]}  video {'ON' if record else 'OFF'}"
                 if session is not None else "SESSION -  (REC START to save)",
                 ui.ORANGE if session is None else ui.RED if record else (ui.GRAY if is_file else ui.ORANGE)),
            ] + ([(f"WEB {web_url}", ui.GRAY)] if web is not None else [])
            # 예전 기록을 보는 중에 새 랩이 들어오면 보던 위치가 밀리지 않게 그만큼 내려 준다
            n_laps = len(timer.laps())
            if view["scroll"] and n_laps > view["laps"]:
                view["scroll"] += n_laps - view["laps"]
            view["laps"] = n_laps
            # ---------------------------------------------------- 그리기
            # 버튼이 timer를 바꿀 수 있으므로 last_draw를 만들기 전에 처리한다
            handle_buttons(frame.t)
            last_draw = (frame, layout, det, timer, info_lines, alerts)
            canvas, view["scroll"], view["button"], view["rec_button"], view["video"] = render(
                *last_draw, window_size(win_size), view["scroll"], qualifying_view(frame.t), rec_state(frame.t),
                team=team_label(), edit=edit_pts)
            cv2.imshow(WIN, canvas)
            if not is_file and now - last_public_check >= PUBLIC_CHECK_S:
                last_public_check = now
                watch_public()
            if public_shown and now - last_public >= PUBLIC_INTERVAL:
                last_public = now
                show_public(frame, det, notice, frame.t)
            # ---------------------------------------------------- 키 입력
            key = ui.read_key(1)
            # ESC가 아래 종료 검사로 넘어가지 않게 먼저 본다. ENTER 뒤에도 결과가 나올 때까지 옮기기 모드를 유지해,
            # 맞추기에 실패하면 바로 다시 옮길 수 있다
            if edit_pts is not None and key in (13, 27, ord("e")):  # 선 옮기기 중: ENTER 적용, ESC·e 취소
                if key == 13:
                    start_realign(frame.t, [list(p) for p in edit_pts])
                else:
                    edit_pts, view["drag"] = None, None
                    log("[realign] 선 옮기기 취소")
                continue
            if key in (ord("q"), 27) or cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("e"):
                edit_pts = [list(p) for p in line_points]
                log("[realign] 선 옮기기: 계측 창에서 양 끝 점을 테이프 근처로 대충 끌어 놓고 ENTER → 근처에서 테이프를 "
                    "찾아 맞춥니다 (ESC 취소). 계측은 계속됩니다")
            elif key == ord("t"):
                press_qualifying(frame.t)
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
            elif key == ord("r"):
                # 카메라가 밀리면 선이 계속 '가려짐'으로 보이므로 가려져 있어도 받는다(맞춘 뒤 테이프 위인지 확인)
                start_realign(frame.t)
            elif key == ord("x"):
                c = timer.void_last()
                log(f"[void] 통과 #{c.n} (t={c.t:.6f}) 무효 처리" if c else "무효 처리할 통과가 없습니다")
                if session is not None:
                    session.write_results(timer)
            elif key == ord("n"):
                press_session(frame.t)
            elif key == ord("s"):
                name = f"screen_{datetime.now():%H%M%S}.png"
                if session is not None:
                    session.save_image(name, canvas)
                else:
                    out_root.mkdir(parents=True, exist_ok=True)
                    cv2.imwrite(str(out_root / name), canvas)
                    log(f"화면 저장: {out_root / name}")
            elif key == ord("b"):
                if is_file:
                    log("녹화본 재생에서는 큰 화면(관람용 화면)을 띄우지 않습니다")
                else:
                    press_public()
            elif key in (ord("["), ord("]")):
                change_threshold(THRESHOLD_STEP if key == ord("]") else -THRESHOLD_STEP, frame.t)
            elif key == ord("p") and is_file:
                paused = True
    except KeyboardInterrupt:
        log("Ctrl+C로 종료")
    finally:
        # 어떻게 끝나든 세션을 닫아 영상·결과 파일을 온전히 남긴다
        source.stop()
        if web is not None:
            web.close()
        if display:
            cv2.destroyAllWindows()
        if session is not None:
            finish_session(session, timer)
        for th in closing:  # REC STOP으로 따로 닫는 중인 세션을 기다린다
            th.join()
    if session is None and judge_in_standby and timer.crossings:
        print("\n" + summary_text(timer, "재생 판정 결과 (저장 안 함)"), flush=True)
    if last_dir is None:
        print("세션 기록을 시작하지 않아 저장한 기록이 없습니다.", flush=True)
    return last_dir


def finish_session(session: Session, timer: LapTimer) -> None:
    """세션 파일을 닫고(남은 영상 인코딩까지 기다림) 요약을 출력한다."""
    session.close(timer)
    print_summary(session.dir)


def save_threshold(cfg_path: Path, threshold: float) -> None:
    """계측 창에서 바꾼 차분 임계값만 설정에 저장한다(나머지는 디스크의 설정 그대로)."""
    disk = Config.load(cfg_path)
    disk.diff.threshold = threshold
    disk.save(cfg_path)


def save_alignment(cfg_path: Path, points, reference: np.ndarray, backup: bool) -> str:
    """계측 중에 다시 맞춘 선 좌표·기준 영상을 설정에 저장한다. 저장한 내용을 설명하는 글을 돌려준다.

    색·차분 임계값 등 나머지는 디스크의 설정 그대로 둔다(실행 옵션으로 바꾼 값이 섞이지 않게 새로 읽음).
    backup이면 바꾸기 전 설정·기준 영상을 *_before_realign으로 남긴다(이번 실행의 첫 저장 때).
    """
    disk = Config.load(cfg_path)
    ref_path = disk.reference_path(cfg_path)
    if backup:
        shutil.copy2(cfg_path, cfg_path.with_name(f"{cfg_path.stem}_before_realign{cfg_path.suffix}"))
        if ref_path.exists():
            shutil.copy2(ref_path, ref_path.with_name(f"{ref_path.stem}_before_realign{ref_path.suffix}"))
    disk.line.points = [list(map(float, p)) for p in points]
    disk.save(cfg_path)
    cv2.imwrite(str(ref_path), reference)
    return f"{cfg_path.name}·{ref_path.name} 저장" + (" (이전 것은 *_before_realign)" if backup else "")


def window_size(default: tuple[int, int]) -> tuple[int, int]:
    """계측 창의 현재 그림 영역 크기. 최소화 등으로 알 수 없으면 기본 크기."""
    try:
        _, _, ww, wh = cv2.getWindowImageRect(WIN)
    except cv2.error:
        return default
    return (ww, wh) if ww >= 400 and wh >= 200 else default


def open_public_window(mon) -> str:
    """관람용 창을 모니터 mon(경기장 큰 화면)에 전체화면으로 띄운다(이미 있으면 옮긴다).
    mon이 None이면 노트북 화면에 일반 창으로. 로그에 남길 설명을 돌려준다.

    창은 더블클릭할 때마다 그 창이 있는 모니터에서 전체화면이 켜지고 꺼진다(손으로 큰 화면에 옮길 때).
    """
    cv2.namedWindow(PUBLIC_WIN, cv2.WINDOW_NORMAL)
    ui.disable_ime(PUBLIC_WIN)
    if mon is None:
        public_windowed()
        return ("[경고] 두 번째 모니터가 없어 관람용 화면을 노트북 화면에 일반 창으로 띄웁니다. "
                "큰 화면을 '확장'(Win+P)으로 연결하면 자동으로 옮깁니다")
    # 그 모니터 안으로 옮긴 뒤 전체화면으로 바꾸면 OpenCV가 창이 있는 모니터를 꽉 채운다
    # (이미 다른 곳에서 전체화면이면 먼저 풀어야 옮겨진다)
    cv2.setWindowProperty(PUBLIC_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
    cv2.moveWindow(PUBLIC_WIN, mon.x, mon.y)
    cv2.resizeWindow(PUBLIC_WIN, mon.width, mon.height)
    cv2.setWindowProperty(PUBLIC_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    # 화면 배율이 다른 모니터 조합에서 좌표가 어긋나 노트북 화면을 덮으면 계측 창이 가려지므로 확인한다
    x, y, ww, wh = cv2.getWindowImageRect(PUBLIC_WIN)
    on = monitor_at(x + ww / 2, y + wh / 2)
    if on is None or on.primary:
        public_windowed()
        return ("[경고] 관람용 화면이 두 번째 모니터로 옮겨지지 않아 일반 창으로 띄웁니다. "
                "창을 큰 화면으로 끌어다 놓고 더블클릭하면 전체화면이 됩니다")
    return (f"관람용 화면: 두 번째 모니터({mon.width}x{mon.height}, 위치 {mon.x},{mon.y})에 전체화면 "
            "(더블클릭으로 전체화면 끄기/켜기)")


def public_windowed() -> None:
    """관람용 창을 전체화면에서 풀어 작은 일반 창으로 놓는다."""
    cv2.setWindowProperty(PUBLIC_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(PUBLIC_WIN, 960, 540)
    cv2.moveWindow(PUBLIC_WIN, 40, 40)


def toggle_public_fullscreen() -> bool:
    """관람용 창의 전체화면을 켜고 끈다. 켜졌으면 True."""
    on = cv2.getWindowProperty(PUBLIC_WIN, cv2.WND_PROP_FULLSCREEN) != cv2.WINDOW_FULLSCREEN
    cv2.setWindowProperty(PUBLIC_WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if on else cv2.WINDOW_NORMAL)
    return on


def public_size() -> tuple[int, int]:
    """관람용 화면을 그릴 크기: 창과 같은 비율에 높이 PUBLIC_H."""
    try:
        _, _, ww, wh = cv2.getWindowImageRect(PUBLIC_WIN)
    except cv2.error:
        ww, wh = 1280, 720
    if ww < 160 or wh < 90:
        ww, wh = 1280, 720
    return max(PANEL_W + 400, round(ww * PUBLIC_H / wh)), PUBLIC_H


def render(frame, layout, det, timer, info_lines, alerts, size: tuple[int, int], scroll: int = 0,
           qualifying: tuple[str, float, bool] = ("ready", 360.0, False), rec: str | None = None,
           public: bool = False, team: tuple[str, tuple] | None = None, edit: list | None = None):
    """창 크기(size)에 꼭 맞춰 그린다. 영상은 왼쪽 열 폭에 맞추고, 그 아래에 샘플점 막대와 상태 줄을 둔다.
    남는 아래 공간은 반으로 나눠 왼쪽은 서울 시간, 오른쪽은 예선 타이머와 버튼이 차지한다.

    scroll은 랩 목록을 최신에서 몇 줄 내려 볼지, rec는 세션 기록 상태(ui.REC_BUTTON의 키),
    team은 패널 제목 자리에 쓸 팀 이름(글자, 색), edit는 선 옮기기(e) 중인 점(영상 좌표).
    (화면, 실제 적용된 scroll, 예선 버튼 사각형, REC 버튼 사각형, 영상 위치(왼쪽 여백 px, 배율))을 돌려준다.
    public(관람용)이면 키 안내·버튼·휠 안내를 빼고 그린다.
    """
    cw, ch = size
    img = frame.image
    h0, w0 = img.shape[:2]
    lw = max(200, cw - PANEL_W)
    # 왼쪽 열 폭과, 띠 뷰·상태 줄·하단 최소 높이를 뺀 세로 공간에 모두 들어가는 배율
    scale = max(0.2, min(lw / w0, (ch - ui.strip_panel_height(layout, lw) - ui.state_bar_height(lw) - HELP_H) / h0))
    # 원본 프레임은 녹화 큐·history와 같은 배열이므로 그 위에 그리지 않는다
    view = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale != 1 else img.copy()
    ui.draw_layout(view, layout, det, scale, outline=layout.closed)  # 가는 선은 점만으로 충분하다(윤곽은 quad만)
    if edit is not None:
        draw_handles(view, edit, scale)
    ui.banners(view, alerts)
    top = np.vstack([view, ui.strip_panel(img, layout, det, view.shape[1])])
    ox = 0
    if top.shape[1] < lw:  # 창이 옆으로 더 넓으면 영상을 가운데에
        pad = np.full((top.shape[0], lw, 3), ui.BAR_BG, np.uint8)
        ox = (lw - top.shape[1]) // 2
        pad[:, ox:ox + top.shape[1]] = top
        top = pad
    top = np.vstack([top, ui.state_bar(top.shape[1], timer, det, frame.t, rec, public)])
    bottom, button = ui.bottom_area(lw, max(HELP_H, ch - top.shape[0]), frame.wall,
                                    None if public else (KEYS_HELP, KEYS_HELP_SHORT), qualifying,
                                    with_button=not public)
    left = np.vstack([top, bottom])
    panel, scroll, rec_button = ui.lap_panel(timer, left.shape[0], PANEL_W, frame.t, info_lines, scroll,
                                             wheel_hint=not public, rec=rec, with_button=not public, team=team)
    # 버튼 사각형은 조각마다의 좌표이므로, on_mouse가 비교할 창 좌표로 옮긴다
    if button is not None:
        oy = top.shape[0]
        button = (button[0], button[1] + oy, button[2], button[3] + oy)
    if rec_button is not None:
        rec_button = (rec_button[0] + lw, rec_button[1], rec_button[2] + lw, rec_button[3])
    return np.hstack([left, panel]), scroll, button, rec_button, (ox, scale)


def crossing_flash(timer: LapTimer, ev) -> tuple[str, float, tuple]:
    """통과 알림 (글자, 끝 시각, 색). 화면 문구는 영문이라 로그 문구를 쓰지 않는다."""
    if ev.crossing.rec_start:
        return "LAP 1 START", ev.t + 3.0, ui.NOTE_OK
    laps = timer.laps()
    if not laps:
        return f"CROSSING #{ev.crossing.n}", ev.t + 1.5, ui.NOTE_OK
    lap = laps[-1]
    return f"CROSSING  lap {lap.n}  {format_time(lap.time)}" + (" s" if lap.time < 60 else ""), ev.t + 1.5, ui.NOTE_OK


def crossing_snapshot(layout, history, crossing) -> np.ndarray:
    """직전 프레임과 처음 가려진 프레임을 나란히 저장한다(이의 제기 대응용).
    세션 기록 시작을 첫 랩 출발로 잡은 통과(rec_start)는 그 시각의 프레임 하나만."""
    items = list(history)
    k = next((i for i, (fr, _) in enumerate(items) if fr.idx == crossing.frame_idx), len(items) - 1)
    if crossing.rec_start:
        picks = [(*items[k], "LAP 1 START (REC START)")]
    else:
        picks = ([(*items[k - 1], "previous")] if k > 0 else []) + [(*items[k], "FIRST OCCLUDED")]
    tiles = []
    for fr, d, label in picks:
        img = fr.image.copy()
        ui.draw_layout(img, layout, d)
        ui.text(img, f"{label}  frame {fr.idx}  t={fr.t:.6f}s", (12, 30), 0.8, ui.YELLOW, 2)
        ui.text(img, f"{kst(fr.wall).strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]} KST", (12, 62), 0.7, ui.WHITE, 2)
        tiles.append(img)
    out = np.hstack(tiles)
    ui.text(out, f"crossing #{crossing.n}", (12, out.shape[0] - 16), 0.8, ui.WHITE, 2)
    return out


def print_summary(session_dir: Path) -> None:
    """세션 폴더의 summary.txt를 콘솔에 출력한다."""
    p = session_dir / "summary.txt"
    if p.exists():
        print("\n" + p.read_text(encoding="utf-8"))


def _resolve(p: str | Path) -> Path:
    """상대 경로를 프로그램 폴더 기준으로 바꾼다(어디서 실행해도 같은 폴더에 저장되게)."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


def main() -> None:
    """명령행 인자를 읽어 입력(카메라 또는 녹화 영상)을 열고 run으로 넘긴다."""
    # 콘솔 인코딩에 없는 글자를 출력해도 죽지 않게 한다
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config.json"))
    ap.add_argument("--video", help="녹화 영상 재생(오프라인 판정·임계값 조정용)")
    ap.add_argument("--frames-csv", help="재생 시 원래 프레임 타임스탬프(세션의 frames.csv)")
    ap.add_argument("--fps", type=float, help="frames.csv 없이 재생할 때 가정할 fps")
    ap.add_argument("--realtime", action="store_true", help="재생을 실제 속도로")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--no-record", action="store_true", help="원본 영상 녹화 끄기(로그는 남음)")
    ap.add_argument("--out", help="세션 저장 폴더 (기본: 설정의 record.out_dir)")
    ap.add_argument("--display-scale", type=float, help="영상 부분 화면 배율 (기본: 화면에 맞게 자동)")
    ap.add_argument("--duration", type=float, help="이 시간(초)만큼 계측한 뒤 자동 종료")
    ap.add_argument("--first-lap-valid", action="store_true",
                    help="첫 랩(기록 시작부터 잰 정지 출발 랩)도 최고 랩 산정에 포함")
    ap.add_argument("--diff-threshold", type=float,
                    help="차분 임계값을 이 값으로 바꿔 판정(녹화본을 다른 임계값으로 다시 판정할 때. 설정 파일은 그대로)")
    ap.add_argument("--public-screen", action="store_true",
                    help="경기장 큰 화면(두 번째 모니터, Win+P '확장')에 관람용 계측 화면을 전체화면으로 함께 띄움")
    ap.add_argument("--team", default="", help="다음 REC START에 붙일 팀 이름(세션 폴더 '팀이름-시각')")
    ap.add_argument("--web", action="store_true", help="중계용 웹 페이지 띄우기(같은 네트워크의 브라우저로 기록 보기)")
    ap.add_argument("--web-port", type=int, default=8080, help="중계용 웹 페이지 포트 (기본 8080, 쓰이고 있으면 다음 번호)")
    a = ap.parse_args()

    cfg_path = Path(a.config).resolve()
    if not cfg_path.exists():
        raise SystemExit(f"설정 파일이 없습니다: {cfg_path}\n먼저 calibrate.py 로 보정하세요.")
    cfg = Config.load(cfg_path)
    if not cfg.line.points:
        raise SystemExit("설정에 출발선 좌표가 없습니다. calibrate.py 로 보정하세요.")
    if a.first_lap_valid:
        cfg.timing.first_lap_valid = True
    if a.diff_threshold is not None:
        print(f"차분 임계값 {a.diff_threshold:g}로 판정합니다 (설정 파일의 값 {cfg.diff.threshold:g} 대신)", flush=True)
        cfg.diff.threshold = a.diff_threshold

    if a.video:
        source = FileSource(a.video, a.frames_csv, a.fps)
        record = False  # 재생은 이미 영상이 있으므로 다시 녹화하지 않는다
    else:
        try:
            cap, info = open_camera(cfg.camera)
        except (CameraError, LookupError) as e:
            raise SystemExit(f"[오류] {e}")
        source = LiveSource(cap, info).start()  # 이 시점부터 캡처 스레드가 프레임을 큐에 쌓는다
        record = cfg.record.enabled and not a.no_record
    run(cfg, cfg_path, source, display=not a.no_display, record=record,
        out_root=Path(a.out).resolve() if a.out else None, display_scale=a.display_scale,
        realtime=a.realtime, duration=a.duration, public=a.public_screen, team=a.team,
        web_port=a.web_port if a.web else None)


if __name__ == "__main__":
    main()

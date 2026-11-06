"""런처 창: 터미널 없이 각 기능을 버튼으로 실행한다.

기능은 같은 exe를 별도 프로세스로 띄워 실행하고(OpenCV 창과 런처가 서로 막지 않게),
그 출력은 아래 로그 칸에 보여 준다. [중지]는 중지 요청 파일을 만들어 녹화 파일을 정상적으로 닫게 한다.

큰 흐름: 버튼 → start()가 하위 프로세스 실행 → _reader 스레드가 출력을 큐에 넣음 → _poll이 Tk 스레드에서
큐를 비워 로그 칸에 표시 → 끝나면 버튼을 되살리고 상태 줄을 새로 고침. 한 번에 한 작업만 돌린다(self.proc).
하위 프로세스에는 환경 변수로 파일 경로를 알려 주고 그 파일로 통신한다: .stop_request(중지), .team_name(팀 이름).
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from .config import DIFF_THRESHOLD_MAX
from .monitors import second_monitor
from .paths import app_dir, source_root

TITLE = "RoboRacer 예선 랩타임 계측"
FONT = "맑은 고딕"
# 콤보 상자 글자 → config의 line.mode 값
MODES = {"가는 테이프 (양 끝·가운데 3점)": "polyline", "넓은 테이프 (네 모서리)": "quad"}
MAX_LOG_LINES = 5000  # 넘으면 앞줄부터 버린다(긴 계측에서 Text 위젯이 느려지지 않게)
MONITOR_POLL_MS = 2000  # 큰 화면(두 번째 모니터) 연결 확인 주기
DEFAULT_CAMERA = "BRIO"  # 보정 설정이 없을 때 카메라 칸의 처음 값


class Launcher:
    """런처 창과, 그 창에서 실행한 하위 프로세스(한 번에 하나)를 관리한다."""

    def __init__(self):
        _enable_dpi_awareness()
        self.dir = app_dir()
        self.stop_file = self.dir / ".stop_request"
        self.team_file = self.dir / ".team_name"  # '팀 이름' 칸 값. 계측 창이 읽어 다음 REC START에 붙인다
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()
        self.root = tk.Tk()
        self.root.title(TITLE)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._build()
        self._write_team()  # 지난번 런처가 남긴 이름을 지운다
        self.refresh_status()
        self.root.after(MONITOR_POLL_MS, self._watch_monitor)

    # ------------------------------------------------------------ 화면 구성

    def _build(self) -> None:
        """위젯을 만든다. 위젯 변수(self.*_var)도 여기서 생기므로 __init__에서 다른 메서드보다 먼저 부른다."""
        r = self.root
        style = ttk.Style(r)
        style.configure(".", font=(FONT, 10))
        style.configure("Big.TButton", font=(FONT, 12, "bold"), padding=(10, 8))
        style.configure("Head.TLabel", font=(FONT, 15, "bold"))
        outer = ttk.Frame(r, padding=12)
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text=TITLE, style="Head.TLabel").pack(anchor="w")
        st = ttk.Frame(outer)
        st.pack(fill="x", pady=(6, 10))
        self.cam_var = tk.StringVar(value="카메라: 확인 중...")
        self.cal_var = tk.StringVar()
        self.screen_var = tk.StringVar()
        self.dir_var = tk.StringVar(value=f"저장 폴더: {self.dir / 'sessions'}")
        for v in (self.cam_var, self.cal_var, self.screen_var, self.dir_var):
            ttk.Label(st, textvariable=v).pack(anchor="w")

        main = ttk.Frame(outer)
        main.pack(fill="x")
        self.buttons: list[ttk.Button] = []  # 작업이 도는 동안 잠글 버튼
        for i, (text, cmd) in enumerate([("① 카메라 확인", self.probe), ("② 출발선 보정", self.calibrate),
                                         ("③ 계측 시작", self.lap_timer)]):
            b = ttk.Button(main, text=text, style="Big.TButton", command=cmd)
            b.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 6, 0))
            main.columnconfigure(i, weight=1)
            self.buttons.append(b)

        tf = ttk.Frame(outer)
        tf.pack(fill="x", pady=(10, 0))
        ttk.Label(tf, text="팀 이름", font=(FONT, 12, "bold")).pack(side="left")
        self.team_var = tk.StringVar()
        ttk.Entry(tf, textvariable=self.team_var, font=(FONT, 13), width=22).pack(side="left", padx=8)
        ttk.Label(tf, text="REC START 전에 입력 → 세션 폴더 '팀이름-시각'. 계측 중에 바꾸면 다음 REC START부터",
                  foreground="#555").pack(side="left")
        self.team_var.trace_add("write", lambda *_: self._write_team())

        opt = ttk.LabelFrame(outer, text="옵션", padding=8)
        opt.pack(fill="x", pady=10)
        self.mode_var = tk.StringVar(value=self._mode_label(self._config().get("line", {}).get("mode", "polyline")))
        ttk.Label(opt, text="카메라").grid(row=0, column=0, sticky="w")
        # 이름 일부나 번호를 직접 적어도 된다. 목록은 _camera_status가 연결된 장치로 채운다
        self.camera_var = tk.StringVar(value=str(self._config().get("camera", {}).get("device", DEFAULT_CAMERA)))
        self.camera_box = ttk.Combobox(opt, textvariable=self.camera_var, width=28)
        self.camera_box.grid(row=0, column=1, sticky="w", padx=6)
        self.camera_box.bind("<<ComboboxSelected>>", lambda _: self.refresh_status())
        ttk.Label(opt, text="보정 방식").grid(row=1, column=0, sticky="w", pady=(6, 0))
        ttk.Combobox(opt, textvariable=self.mode_var, values=list(MODES), state="readonly",
                     width=28).grid(row=1, column=1, sticky="w", padx=6, pady=(6, 0))
        self.record_var = tk.BooleanVar(value=True)
        self.first_lap_var = tk.BooleanVar(value=False)
        # 두 번째 모니터(경기장 큰 화면)가 '확장'으로 연결돼 있으면 켜 둔다(런처를 켠 뒤 연결해도 _watch_monitor가 켬)
        self.monitor = second_monitor()
        self.public_var = tk.BooleanVar(value=self.monitor is not None)
        ttk.Checkbutton(opt, text="계측 중 원본 영상 녹화", variable=self.record_var).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        ttk.Checkbutton(opt, text="경기장 큰 화면(두 번째 모니터)에 관람용 계측 화면 띄우기 (③ 계측 시작에만 적용)",
                        variable=self.public_var).grid(row=3, column=0, columnspan=3, sticky="w")
        self.web_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text="중계용 웹 페이지 띄우기 (같은 와이파이의 다른 노트북 브라우저로 지금 경기 기록 보기, ③ 계측 시작에만)",
                        variable=self.web_var).grid(row=4, column=0, columnspan=3, sticky="w")
        ttk.Checkbutton(opt, text="첫 랩(기록 시작부터 잰 정지 출발 랩)도 최고 랩에 포함",
                        variable=self.first_lap_var).grid(row=5, column=0, columnspan=3, sticky="w")
        ttk.Label(opt, text="시간 제한(초, 비우면 무제한)").grid(row=6, column=0, sticky="w", pady=(6, 0))
        self.duration_var = tk.StringVar()
        ttk.Entry(opt, textvariable=self.duration_var, width=10).grid(row=6, column=1, sticky="w", padx=6,
                                                                      pady=(6, 0))
        ttk.Label(opt, text="재생 판정 차분 임계값").grid(row=7, column=0, sticky="w", pady=(6, 0))
        self.replay_thr_var = tk.StringVar()
        ttk.Entry(opt, textvariable=self.replay_thr_var, width=10).grid(row=7, column=1, sticky="w", padx=6,
                                                                        pady=(6, 0))
        ttk.Label(opt, text="비우면 녹화 당시 값. 보통 40~60 (녹화본 재생 판정에만 적용, 설정 파일은 그대로)",
                  foreground="#555").grid(row=7, column=2, sticky="w", pady=(6, 0))

        sub = ttk.Frame(outer)
        sub.pack(fill="x")
        for text, cmd in [("녹화본 재생 판정", self.replay), ("세션 분석", self.analyze),
                          ("백업 녹화", self.record), ("세션 폴더 열기", self.open_sessions)]:
            b = ttk.Button(sub, text=text, command=cmd)
            b.pack(side="left", padx=(0, 6))
            # '세션 폴더 열기'는 작업 중에도 쓸 수 있게 잠그지 않는다
            if cmd != self.open_sessions:
                self.buttons.append(b)
        self.stop_btn = ttk.Button(sub, text="■ 중지", command=self.stop, state="disabled")
        self.stop_btn.pack(side="right")

        ttk.Label(outer, text="계측 창은 대기(저장 안 함)로 켜집니다. REC START 버튼(n 키) 또는 예선 START를 누르면 "
                              "그때부터 세션을 저장하고, REC STOP을 두 번 누르면 끝납니다(다음 차량은 다시 REC START).\n"
                              "계측 창 키:  n 기록 시작/종료 · t 예선 타이머 · q 종료 · r 선 다시 맞추기(카메라가 밀렸을 때) · "
                              "e 선 직접 옮기기 · [ ] 차분 임계값 -/+5 · x 마지막 통과 무효 · s 화면 저장 · f 전체화면 · "
                              "b 큰 화면 열기/닫기\n"
                              "충돌로 카메라가 밀려도 계측을 멈추지 말고 계측 창에서 r을 누르세요(안 맞으면 e로 점을 끌어 옮기고 ENTER). "
                              "큰 화면·계측은 그대로 이어집니다.",
                  foreground="#555").pack(anchor="w", pady=(10, 2))
        self.log = ScrolledText(outer, height=16, width=100, font=("Consolas", 9), state="disabled")
        self.log.pack(fill="both", expand=True)

    @staticmethod
    def _mode_label(mode: str) -> str:
        """config의 line.mode 값을 콤보 상자 글자로 바꾼다. 모르는 값이면 첫 항목."""
        return next((k for k, v in MODES.items() if v == mode), next(iter(MODES)))

    def _config(self) -> dict:
        """설정 파일을 읽는다. 아직 없거나 깨져 있어도 런처는 떠야 하므로 빈 dict를 돌려준다."""
        try:
            with open(self.dir / "config.json", encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    # ------------------------------------------------------------ 상태 표시

    def refresh_status(self) -> None:
        """보정·큰 화면·카메라 상태 줄을 새로 고친다. 카메라 조회는 몇 초 걸려 스레드로 돌린다(창이 멈추지 않게)."""
        cfg = self._config()
        ref = self.dir / cfg.get("reference_image", "reference.png")
        if cfg.get("line", {}).get("points") and ref.exists():
            line = cfg["line"]
            when = datetime.fromtimestamp(ref.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            kind = "가는 테이프" if line.get("mode") == "polyline" else "넓은 테이프"
            self.cal_var.set(f"보정: 있음 ({when}, {kind}, 샘플점 {line.get('num_samples')}개)")
        else:
            self.cal_var.set("보정: 없음 — ② 출발선 보정을 먼저 하세요")
        self._show_monitor()
        # 작업 스레드에서는 Tk 변수를 읽으면 안 되므로 값을 넘긴다
        threading.Thread(target=self._camera_status, args=(self._camera(),), daemon=True).start()

    def _write_team(self) -> None:
        """'팀 이름' 칸을 파일로 넘긴다. 계측 창이 읽는 도중에 반쯤 쓴 내용을 보지 않게 바꿔치기로 쓴다."""
        tmp = self.team_file.with_suffix(".tmp")
        try:
            tmp.write_text(self.team_var.get().strip(), encoding="utf-8")
            os.replace(tmp, self.team_file)
        except OSError as e:
            self._append(f"[팀 이름 저장 실패] {e}\n")

    def _show_monitor(self) -> None:
        mon = self.monitor
        self.screen_var.set(f"큰 화면: 두 번째 모니터 {mon.width}x{mon.height} 연결됨 (확장)" if mon else
                            "큰 화면: 없음 — 연결했는데 노트북 화면이 그대로 보이면 Win+P → '확장'으로 바꾸세요")

    def _watch_monitor(self) -> None:
        """큰 화면을 꽂거나 뽑으면 상태 줄을 바꾸고, 새로 연결되면 '큰 화면 띄우기'를 켠다."""
        mon = second_monitor()
        if mon != self.monitor:
            if mon is not None and self.monitor is None:
                self.public_var.set(True)
                self._append(f"[큰 화면] 두 번째 모니터 {mon.width}x{mon.height} 연결됨 → '큰 화면 띄우기'를 켰습니다"
                             + (" (계측 중이면 계측 창이 큰 화면에 띄웁니다. 안 뜨면 계측 창에서 b 키)\n"
                                if self.proc is not None else "\n"))
            elif mon is None:
                self._append("[큰 화면] 두 번째 모니터 연결이 끊겼습니다\n")
            self.monitor = mon
            self._show_monitor()
        self.root.after(MONITOR_POLL_MS, self._watch_monitor)

    def _camera(self) -> str:
        """카메라 칸의 값(이름 일부 또는 장치 번호). 비었으면 기본값."""
        return self.camera_var.get().strip() or DEFAULT_CAMERA

    def _camera_status(self, camera: str) -> None:
        """(작업 스레드) 연결된 카메라를 조회해 카메라 칸의 목록을 채우고, 고른 카메라의 모델·USB 연결을 상태 줄에 쓴다."""
        from .devices import identify_model, list_msmf_devices, windows_usb_link
        names: list[str] = []
        try:
            want = camera.lower()
            devs = list_msmf_devices()
            names = [d.name for d in devs]
            dev = next((d for d in devs if want in d.name.lower() or want == str(d.index)), None)
            if dev is None:
                # 다른 카메라를 자동으로 고르지 않는다. 대회장에서 노트북 내장 카메라로 잘못 재는 일을 막기 위함이다
                text = (f"카메라: '{camera}'를 찾지 못함 — 아래 옵션의 카메라 칸에서 고르세요 "
                        f"(연결된 장치: {', '.join(names) or '없음'})")
            else:
                model = identify_model(dev)
                link = windows_usb_link(dev.vid, dev.pid)
                text = f"카메라: {dev.name}" + (f" [{model.model}]" if model else "") + (f" · {link}" if link else "")
        except Exception as e:
            text = f"카메라: 확인 실패 ({e})"
        # Tk 위젯은 메인 스레드에서만 만져야 하므로 after로 넘긴다
        self.root.after(0, self._show_camera, text, names)

    def _show_camera(self, text: str, names: list[str]) -> None:
        self.cam_var.set(text)
        self.camera_box.configure(values=names)

    # ------------------------------------------------------------ 기능 실행

    def _duration(self) -> str | None:
        """'시간 제한' 칸의 값(초, 문자열). 비었으면 None.

        숫자가 아니면 경고 창을 띄운 뒤 ValueError를 다시 던져 호출한 쪽이 실행을 멈추게 한다.
        """
        v = self.duration_var.get().strip()
        if not v:
            return None
        try:
            return str(float(v))
        except ValueError:
            messagebox.showwarning(TITLE, "시간 제한은 숫자(초)로 입력하세요.")
            raise

    def probe(self) -> None:
        # 한 번은 3초지만 모드 4개 × 자동·수동 노출을 재고 매번 카메라를 다시 열어 1분쯤 걸린다
        self.start("probe_camera", ["--device", self._camera(), "--seconds", "3"], "카메라 확인 (약 1분)")

    def calibrate(self) -> None:
        self.start("calibrate", ["--mode", MODES[self.mode_var.get()], "--camera", self._camera()], "출발선 보정")

    def lap_timer(self) -> None:
        """③ 계측 시작: 옵션을 명령줄 인자로 바꿔 lap_timer를 실행한다."""
        if not (self.dir / "config.json").exists():
            messagebox.showinfo(TITLE, "보정 설정이 없습니다. ② 출발선 보정을 먼저 하세요.")
            return
        args = []
        recording = self.record_var.get()
        if not recording:
            # 녹화가 꺼진 채 계측해 나중에 재생 판정을 못 하는 일을 막는다
            if not messagebox.askyesno(TITLE, "'계측 중 원본 영상 녹화'가 꺼져 있습니다.\n"
                                              "녹화하지 않으면 나중에 '녹화본 재생 판정'을 할 수 없습니다.\n\n"
                                              "녹화 없이 계측을 시작할까요?"):
                return
            args.append("--no-record")
        public = self.public_var.get()
        # self.monitor는 최대 2초 전 값이라 시작 직전에 다시 확인한다
        mon = second_monitor()
        if public and mon is None:
            # '복제'로 연결돼 있으면 큰 화면에 노트북 화면(관리 화면 포함)이 그대로 나간다
            if not messagebox.askyesno(TITLE, "두 번째 모니터가 보이지 않습니다.\n"
                                              "큰 화면이 '복제'로 연결돼 있으면 Win+P → '확장'으로 바꾼 뒤 다시 누르세요.\n\n"
                                              "관람용 화면을 노트북 화면에 일반 창으로 띄워 시작할까요?"):
                self.refresh_status()
                return
        if public:
            args.append("--public-screen")
        if self.web_var.get():
            args.append("--web")
        if self.first_lap_var.get():
            args.append("--first-lap-valid")
        try:
            d = self._duration()
        except ValueError:
            return
        if d:
            args += ["--duration", d]
        # 큰 화면을 끄고 시작해도 모니터가 없었으면 계측 중에 연결할 때 띄운다(lap_timer.watch_public)
        screen = "켬" if public else "끔" if mon else "연결하면 띄움"
        self.start("lap_timer", args, f"계측 (원본 녹화 {'켬' if recording else '끔'}, 큰 화면 {screen}, "
                                      f"웹 페이지 {'켬' if self.web_var.get() else '끔'})")

    def replay(self) -> None:
        """녹화본을 다시 판정한다. 카메라 없이 차분 임계값만 바꿔 되풀이해 볼 수 있다."""
        thr = self.replay_thr_var.get().strip()
        if thr:
            try:
                if float(thr) < 5:  # 계측 창의 [ ] 키와 같은 하한
                    raise ValueError
            except ValueError:
                messagebox.showwarning(TITLE, "재생 판정 차분 임계값은 5 이상의 숫자로 입력하세요(비우면 녹화 당시 값).")
                return
        d = self._ask_session("재생할 세션 폴더 선택 (video.avi가 있는 폴더)")
        if not d:
            return
        # 랩타임은 frames.csv의 타임스탬프로 다시 재므로 영상만으로는 부족하다
        need = [d / "video.avi", d / "frames.csv"]
        if not all(p.exists() for p in need):
            with_video = sorted((p.parent.name for p in (self.dir / "sessions").glob("*/video.avi")), reverse=True)
            listing = "\n".join(with_video[:10]) or "(없음)"
            messagebox.showwarning(TITLE, f"'{d.name}' 폴더에는 원본 영상(video.avi)이 없습니다.\n"
                                          "원본 녹화를 끈 채 계측한 세션은 재생 판정을 할 수 없습니다.\n\n"
                                          f"영상이 있는 세션(최근 10개):\n{listing}")
            return
        # 세션 폴더에 복사된 녹화 당시 보정을 우선 쓴다(카메라 위치가 그 영상과 맞으므로)
        cfg = d / "config.json"
        try:
            has_line = bool(json.loads(cfg.read_text(encoding="utf-8"))["line"]["points"])
        except (OSError, ValueError, KeyError):
            has_line = False
        if not (has_line and (d / "reference.png").exists()):
            # 보정 없이 원본만 녹화한 세션: 지금 보정으로 재생하면 카메라 위치가 달라졌을 때 결과가 틀린다
            if not messagebox.askyesno(TITLE, f"'{d.name}'에는 녹화 당시의 보정 정보가 없습니다.\n"
                                              "현재 보정으로 재생할까요?\n"
                                              "(그 뒤 카메라가 움직였다면 출발선 위치가 맞지 않아 결과가 틀립니다)"):
                return
            cfg = self.dir / "config.json"
        try:
            recorded = float(json.loads(cfg.read_text(encoding="utf-8"))["diff"]["threshold"])
        except (OSError, ValueError, KeyError, TypeError):
            recorded = None
        # --realtime: 사람이 화면을 보며 확인할 수 있게 실제 속도로 재생한다
        args = ["--config", str(cfg), "--video", str(need[0]), "--frames-csv", str(need[1]), "--realtime"]
        if thr:
            args += ["--diff-threshold", str(float(thr))]
        rec_txt = f"{recorded:g}" if recorded is not None else "?"
        self.start("lap_timer", args, f"재생 판정: {d.name} (차분 임계값 "
                                      + (f"{float(thr):g}, 녹화 당시 {rec_txt})" if thr else f"{rec_txt}, 녹화 당시 값)"))
        if not thr and recorded is not None and recorded > DIFF_THRESHOLD_MAX:
            self._append(f"[주의] 이 세션은 차분 임계값 {recorded:g}로 기록됐습니다(보통 40~60). 어두운 차를 놓쳤을 수 있으니 "
                         "옵션의 '재생 판정 차분 임계값'에 45 정도를 넣고 다시 판정해 보세요. "
                         "재생 중에도 계측 창의 [ ] 키로 5씩 바꿀 수 있습니다.\n")

    def analyze(self) -> None:
        d = self._ask_session("분석할 세션 폴더 선택")
        if d:
            self.start("analyze_session", [str(d)], f"세션 분석: {d.name}")

    def record(self) -> None:
        """백업 녹화(판정 없이 원본만). 시간 제한 칸이 비어 있으면 300초."""
        try:
            d = self._duration() or "300"
        except ValueError:
            return
        self.start("record", ["--camera", self._camera(), "--seconds", d], f"백업 녹화 {float(d):g}초")

    def open_sessions(self) -> None:
        p = self.dir / "sessions"
        p.mkdir(exist_ok=True)
        os.startfile(p)  # Windows 전용: 탐색기로 연다

    def _ask_session(self, title: str) -> Path | None:
        """세션 폴더를 고르는 대화상자. 취소하면 None."""
        p = self.dir / "sessions"
        d = filedialog.askdirectory(title=title, initialdir=p if p.exists() else self.dir)
        return Path(d) if d else None

    def start(self, tool: str, args: list[str], label: str) -> None:
        """tool을 하위 프로세스로 실행하고 출력 읽기를 시작한다. 이미 실행 중이면 거절한다."""
        if self.proc is not None:
            messagebox.showwarning(TITLE, "다른 작업이 실행 중입니다. 끝나거나 [중지]한 뒤 다시 누르세요.")
            return
        # 지난 작업이 남긴 중지 요청 때문에 새 작업이 바로 끝나지 않게 지운다
        self.stop_file.unlink(missing_ok=True)
        # exe는 자기 자신을, 소스 실행은 app.py를 도구 이름과 함께 다시 부른다
        if getattr(sys, "frozen", False):
            cmd = [sys.executable, tool, *args]
        else:
            cmd = [sys.executable, str(source_root() / "app.py"), tool, *args]
        # 연동 파일 경로를 넘긴다. 로그는 파이프로 읽으므로 인코딩을 UTF-8로 고정하고, OpenCV의 자잘한 로그는 끈다
        env = dict(os.environ, LAPTIMER_STOP_FILE=str(self.stop_file), LAPTIMER_TEAM_FILE=str(self.team_file),
                   OPENCV_LOG_LEVEL="ERROR", PYTHONIOENCODING="utf-8")
        self._append(f"\n===== {label} 시작 ({datetime.now():%H:%M:%S}) =====\n")
        try:
            # CREATE_NO_WINDOW: 콘솔 창을 따로 띄우지 않는다. stderr도 같은 파이프로 받아 순서대로 보여 준다
            self.proc = subprocess.Popen(cmd, cwd=self.dir, env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            self._append(f"[실행 실패] {e}\n")
            self.proc = None
            return
        self._set_running(True)
        threading.Thread(target=self._reader, args=(self.proc,), daemon=True).start()
        self.root.after(100, self._poll)

    def _reader(self, proc: subprocess.Popen) -> None:
        """(작업 스레드) 하위 프로세스 출력을 줄 단위로 큐에 넣는다. Tk는 만지지 않고, 끝나면 None으로 알린다."""
        for raw in iter(proc.stdout.readline, b""):
            self.lines.put(raw.decode("utf-8", "replace").replace("\r\n", "\n"))
        proc.wait()
        self.lines.put(None)

    def _poll(self) -> None:
        """(Tk 스레드) 큐에 쌓인 출력을 로그 칸으로 옮긴다. 끝났으면 뒷정리하고, 아니면 0.1초 뒤에 다시 부른다."""
        done = False
        try:
            while True:
                line = self.lines.get_nowait()
                if line is None:
                    done = True
                    break
                self._append(line)
        except queue.Empty:
            pass
        if done:
            code = self.proc.returncode
            self._append(f"===== 종료 ({datetime.now():%H:%M:%S}{'' if code == 0 else f', 코드 {code}'}) =====\n")
            self.proc = None
            self.stop_file.unlink(missing_ok=True)
            self._set_running(False)
            self.refresh_status()
        else:
            self.root.after(100, self._poll)

    def stop(self) -> None:
        """중지 요청 파일로 스스로 끝낼 기회를 주고, 8초 안에 안 끝나면 강제 종료한다(강제 종료는 녹화 파일을 닫지 못한다)."""
        if self.proc is None:
            return
        self.stop_file.touch()
        self._append("[중지 요청] 녹화 파일을 닫는 중...\n")
        proc = self.proc  # 8초 뒤에는 self.proc이 다음 작업으로 바뀌었을 수 있다

        def force():
            if proc.poll() is None:
                proc.terminate()
                self._append("[강제 종료]\n")
        self.root.after(8000, force)

    def _set_running(self, running: bool) -> None:
        for b in self.buttons:
            b.configure(state="disabled" if running else "normal")
        self.stop_btn.configure(state="normal" if running else "disabled")

    def _append(self, text: str) -> None:
        """로그 칸에 글을 덧붙인다(Tk 스레드 전용). 평소 disabled인 칸은 잠깐 풀어야 코드에서도 쓸 수 있다."""
        self.log.configure(state="normal")
        self.log.insert("end", text)
        extra = int(self.log.index("end-1c").split(".")[0]) - MAX_LOG_LINES
        if extra > 0:
            self.log.delete("1.0", f"{extra + 1}.0")
        self.log.see("end")
        self.log.configure(state="disabled")

    def on_close(self) -> None:
        """창을 닫을 때: 작업이 돌고 있으면 확인 후 stop()처럼 끝내고, 연동 파일을 지운다."""
        if self.proc is not None:
            if not messagebox.askyesno(TITLE, "실행 중인 작업이 있습니다. 중지하고 닫을까요?"):
                return
            self.stop_file.touch()
            # 창을 닫는 중이므로 Tk 이벤트 루프를 잠시 막아도 괜찮다
            deadline = time.time() + 8
            while self.proc.poll() is None and time.time() < deadline:
                time.sleep(0.1)
            if self.proc.poll() is None:
                self.proc.terminate()
        self.stop_file.unlink(missing_ok=True)
        self.team_file.unlink(missing_ok=True)
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def _enable_dpi_awareness() -> None:
    """고해상도 화면에서 런처 글자가 흐리지 않게 한다(런처 프로세스에만 적용)."""
    if sys.platform == "win32":
        try:
            import ctypes
            # 1 = PROCESS_SYSTEM_DPI_AWARE. 창을 만들기 전에 불러야 하므로 Launcher.__init__ 맨 앞에서 부른다
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass

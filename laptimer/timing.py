"""통과 판정 상태 머신과 랩 계산.

IDLE ──(선 온전 확인)──▶ ARMED ──(가려짐이 confirm_frames 동안 이어짐)──▶ 통과 시각(첫 프레임) 기록
  ▲                                                  │
  └── LOCKOUT (lockout_s 동안 무시) ◀────────────────┘

계측 세션의 타이머(start_lap)는 기록을 시작한 프레임을 통과 #1(첫 랩 출발)로 바로 기록하고 실제 통과처럼
LOCKOUT으로 잠근다. 차량을 선에 붙여 놓고 시작하면 선이 이미 가려져 있어 ARMED가 되지 않으므로,
이렇게 하지 않으면 첫 바퀴를 돌아온 통과가 #1이 되어 첫 랩이 통째로 빠진다.

각 상태가 필요한 이유
  IDLE     선이 비어 있는 것을 확인할 때까지 기다린다. 차가 선 위에 서 있거나 통과 직후 차체가 남아 있을 때
           그 가림을 새 통과로 세지 않기 위함이다.
  ARMED    여기서만 통과를 기록한다. 가려짐이 시작된 첫 프레임을 후보로 잡아 두고 confirm_frames 동안 이어지면 확정한다.
           확정은 몇 프레임 늦지만 기록 시각은 첫 프레임이므로 확인 때문에 랩타임이 어긋나지 않는다.
  LOCKOUT  한 번 통과한 차의 나머지 차체나 그림자가 다시 통과로 세어지지 않게 정해진 시간 동안 무시한다.

판정은 프레임 타임스탬프만 쓴다. 벽시계는 기록용이므로, 같은 타임스탬프로 재생하면 실시간 계측과 같은 결과가 나온다.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum

from .config import DecisionConfig, TimingConfig
from .detector import Detection


class State(str, Enum):
    """상태 머신의 상태. 값이 frames.csv의 state 열에 그대로 적힌다."""

    IDLE = "IDLE"
    ARMED = "ARMED"
    LOCKOUT = "LOCKOUT"


@dataclass
class Crossing:
    """통과 기록 한 건. 비율과 샘플 구간은 첫 프레임의 값으로, 사후 점검에 쓴다."""

    n: int                     # 1부터
    frame_idx: int             # 선이 처음 가려진 프레임
    t: float                   # 그 프레임의 타임스탬프(초) — 공식 통과 시각
    t_prev: float | None       # 직전 프레임 타임스탬프. 실제 통과는 (t_prev, t] 사이
    wall: float                # 벽시계(epoch 초). 표시·기록은 서울 시간(KST)
    occluded_ratio: float      # 가려진 샘플 비율
    run_start: int             # 가장 긴 가려짐 구간의 시작 샘플
    run_len: int               # 그 구간 길이(샘플 수)
    void: bool = False         # 사람이 무효 처리한 통과. 랩 계산에서 빠진다
    rec_start: bool = False    # 선을 지난 것이 아니라 세션 기록 시작 시각을 첫 랩 출발로 잡은 통과


@dataclass
class Lap:
    """연속한 두 유효 통과 사이의 한 바퀴."""

    n: int                     # 1부터
    start: Crossing
    end: Crossing
    time: float                # end.t - start.t (초)
    counted: bool              # 최고 랩 산정 대상인지
    note: str = ""             # 사람이 읽을 설명(정지 출발 랩 등)
    after_time_up: bool = False  # 예선 타이머가 끝난 뒤에 끝난 랩


@dataclass
class Event:
    """update()가 계측 루프에 알리는 일. 로그와 화면 표시에 쓴다."""

    kind: str                  # armed | crossing | rejected | lockout_end | long_occlusion | occlusion_end
    t: float                   # 일어난 시각(초). rejected는 후보의 첫 프레임 시각
    frame_idx: int
    message: str               # 로그에 적는 문구
    crossing: Crossing | None = None  # kind가 crossing일 때의 기록


class LapTimer:
    """프레임별 판정을 받아 통과를 기록하고 랩을 계산한다. 화면이나 저장과는 Event로만 이어진다."""

    def __init__(self, decision: DecisionConfig, timing: TimingConfig, start_lap: bool = False):
        """start_lap이면 처음 받은 프레임(세션 기록 시작)을 통과 #1(첫 랩 출발)로 기록한다."""
        self.decision = decision
        self.timing = timing
        self.start_lap = start_lap
        self.state = State.IDLE
        self.crossings: list[Crossing] = []
        self._intact_count = 0                  # IDLE에서 선 온전이 이어진 프레임 수
        self._lockout_until = 0.0               # LOCKOUT이 끝나는 시각
        self._prev_t: float | None = None       # 직전 프레임 시각
        self.occluded_since: float | None = None  # 장시간 가림 경고용 가려짐 시작 시각
        self._warned = False                    # 이번 가림에 이미 경고했는지
        self._pending: Crossing | None = None   # 확인 중인 통과 후보(첫 가려진 프레임)
        self._pending_frames = 0
        self.time_up_t: float | None = None      # 예선 타이머 종료 시각(시작했을 때만)

    def update(self, frame_idx: int, t: float, det: Detection, wall: float) -> list[Event]:
        """프레임 하나를 처리하고 이번 프레임에 생긴 이벤트를 돌려준다. 프레임은 시간 순서대로 넣는다."""
        events: list[Event] = []
        t_prev, self._prev_t = self._prev_t, t
        if t_prev is None and self.start_lap:
            # 기록 시작 = 첫 랩 출발. 실제 통과처럼 lockout_s 동안 잠가, 선 바로 뒤에 세워 둔 차량이
            # 출발하며 선을 지나는 것을 첫 랩의 끝으로 세지 않게 한다
            c = Crossing(1, frame_idx, t, None, wall, det.occluded_ratio, det.run_start, det.max_run,
                         rec_start=True)
            self.crossings.append(c)
            self.state = State.LOCKOUT
            self._lockout_until = t + self.timing.lockout_s
            events.append(Event("crossing", t, frame_idx,
                                f"통과 #1 = 첫 랩 출발 (세션 기록 시작, {self.timing.lockout_s:g}초 잠금)", c))

        # 장시간 가려짐 경고 (삼각대 밀림, 선 위의 사람 등)
        if det.occluded:
            if self.occluded_since is None:
                self.occluded_since = t
            elif not self._warned and t - self.occluded_since >= self.timing.long_occlusion_warn_s:
                self._warned = True
                events.append(Event("long_occlusion", t, frame_idx,
                                    f"선이 {t - self.occluded_since:.1f}초 이상 계속 가려져 있습니다"))
        elif self.occluded_since is not None:
            if self._warned:
                events.append(Event("occlusion_end", t, frame_idx,
                                    f"가려짐 해제 (지속 {t - self.occluded_since:.1f}초)"))
            self.occluded_since = None
            self._warned = False

        # 아래 IDLE 검사가 elif가 아니므로, 잠금이 풀린 이 프레임부터 바로 선 온전을 세기 시작한다
        if self.state == State.LOCKOUT and t >= self._lockout_until:
            self.state = State.IDLE
            self._intact_count = 0
            events.append(Event("lockout_end", t, frame_idx, "LOCKOUT 종료"))

        if self.state == State.IDLE:
            # 연속으로 세어야 한다. 온전하지 않은 프레임(가려짐과 온전 사이 구간 포함)이 끼면 처음부터 다시 센다
            self._intact_count = self._intact_count + 1 if det.intact else 0
            if self._intact_count >= self.decision.arm_frames:
                self.state = State.ARMED
                events.append(Event("armed", t, frame_idx, "선 온전 확인 → ARMED"))
        elif self.state == State.ARMED:
            if det.occluded:
                # 가려짐이 confirm_frames 동안 이어져야 통과로 인정한다. 기록 시각은 첫 프레임 그대로
                if self._pending is None:
                    # 후보의 시각과 값은 모두 첫 프레임 것이다. n은 무효 처리된 통과까지 세어 매긴다
                    self._pending = Crossing(len(self.crossings) + 1, frame_idx, t, t_prev, wall,
                                             det.occluded_ratio, det.run_start, det.max_run)
                    self._pending_frames = 0
                self._pending_frames += 1
                if self._pending_frames >= self.decision.confirm_frames:
                    c, self._pending = self._pending, None
                    self.crossings.append(c)
                    self.state = State.LOCKOUT
                    # 잠금은 확정한 프레임이 아니라 첫 프레임부터 잰다
                    self._lockout_until = c.t + self.timing.lockout_s
                    laps = self.laps()
                    msg = f"통과 #{c.n}" + (f"  랩 {laps[-1].n}: {format_time(laps[-1].time)}" if laps else "")
                    events.append(Event("crossing", t, frame_idx, msg, c))
            elif self._pending is not None:
                # 확정 전에 풀리면 깜빡임으로 보고 후보만 버린다. ARMED는 유지하므로 다음 가림을 바로 볼 수 있다
                p, self._pending = self._pending, None
                events.append(Event("rejected", p.t, p.frame_idx,
                                    f"짧은 가림 무시: {self._pending_frames}프레임 "
                                    f"(샘플 {p.run_start}~{p.run_start + p.run_len - 1})"))
        return events

    def confirm_count(self) -> int:
        """확인 중인 통과 후보의 프레임 수(후보가 없으면 0). 화면의 CONFIRM n/m 표시에 쓴다."""
        return self._pending_frames if self._pending is not None else 0

    def lockout_left(self, t: float) -> float:
        """LOCKOUT이 끝날 때까지 남은 시간(초). LOCKOUT이 아니면 0."""
        return max(0.0, self._lockout_until - t) if self.state == State.LOCKOUT else 0.0

    def rearm(self) -> None:
        """선 위치·기준 영상을 바꾼 뒤: 확인 중이던 통과 후보를 버리고, 선이 새 판정으로 다시 온전해야
        ARMED가 되게 한다(바뀌는 순간의 판정 차이를 통과로 세지 않게). LOCKOUT 중이면 그대로 둔다."""
        self._pending = None
        self._intact_count = 0
        if self.state == State.ARMED:
            self.state = State.IDLE

    def void_last(self) -> Crossing | None:
        """마지막 유효 통과를 무효 처리한다(사람이 선을 밟은 경우 등)."""
        for c in reversed(self.crossings):
            if not c.void:
                # 지우지 않고 표시만 한다. crossings.csv에 기록이 남는다
                c.void = True
                return c
        return None

    def valid_crossings(self) -> list[Crossing]:
        return [c for c in self.crossings if not c.void]

    def laps(self) -> list[Lap]:
        """유효 통과를 이어 랩 목록을 새로 만든다. 무효 통과를 빼고 이으므로 그 앞뒤 랩은 한 랩으로 합쳐진다."""
        cs = self.valid_crossings()
        # 기록 시작을 무효로 했으면 남은 첫 통과가 느린 출발 직후인지 달리던 중인지 알 수 없다. 정상 랩을 최고 랩에서
        # 잃는 쪽이 더 큰 손해이므로(느린 출발 직후 랩은 어차피 느리다) 세어 주고 비고로 남겨 확인할 수 있게 한다
        start_voided = any(c.rec_start and c.void for c in self.crossings)
        laps = []
        for i, (a, b) in enumerate(zip(cs, cs[1:]), start=1):
            # 첫 랩은 정지 상태에서 출발해 다른 랩과 조건이 달라 기본으로 최고 랩에서 뺀다
            first = i == 1 and not self.timing.first_lap_valid and not start_voided
            late = self.time_up_t is not None and b.t > self.time_up_t
            notes = (["정지 출발 랩(최고 랩 제외)"] if first else []) + \
                (["기록 시작 무효 뒤 첫 랩"] if i == 1 and start_voided else []) + \
                (["기록 시작 시각부터 잼"] if a.rec_start else []) + (["예선 시간 종료 후"] if late else [])
            laps.append(Lap(i, a, b, b.t - a.t, counted=not first, note=", ".join(notes), after_time_up=late))
        return laps

    def best_lap(self) -> Lap | None:
        """지금까지의 최고 랩. 목록의 랩과 `is`로 견주려면 best_of를 쓴다."""
        return best_of(self.laps())


def best_of(laps: list[Lap]) -> Lap | None:
    """laps 중 최고 랩(그 목록의 객체). laps()는 부를 때마다 새 객체를 만들므로, 목록의 랩과 `is`로
    견주려면 best_lap() 대신 같은 목록으로 이것을 쓴다."""
    counted = [lap for lap in laps if lap.counted]
    return min(counted, key=lambda lap: lap.time) if counted else None


class QualifyingClock:
    """예선 세션 타이머(기본 6분). 시각은 랩과 같은 프레임 타임스탬프 기준이라 녹화본 재생에서도 같게 동작한다.

    버튼: 대기 중 누르면 시작. 진행 중에는 한 번 누르면 확인 대기(CONFIRM_S초), 그 안에 다시 누르면 중지·초기화.
    끝난 뒤 누르면 초기화.
    """

    CONFIRM_S = 3.0

    def __init__(self, duration_s: float):
        self.duration = duration_s
        self.start_t: float | None = None
        self._confirm_until: float | None = None
        self._ended = False

    @property
    def end_t(self) -> float | None:
        """예선이 끝나는 시각(시작 전이면 None)."""
        return None if self.start_t is None else self.start_t + self.duration

    def state(self, t: float) -> str:
        """ready | running | finished 중 하나."""
        if self.start_t is None:
            return "ready"
        return "running" if t < self.end_t else "finished"

    def remaining(self, t: float) -> float:
        """남은 시간(초). 시작 전이면 전체 시간, 끝났으면 0."""
        return self.duration if self.start_t is None else max(0.0, self.end_t - t)

    def confirming(self, t: float) -> bool:
        """중지 확인을 기다리는 중인지."""
        return self._confirm_until is not None and t < self._confirm_until

    def press(self, t: float) -> str:
        """버튼을 눌렀을 때. start | confirm | stop | reset 중 하나를 돌려준다."""
        st = self.state(t)
        if st == "ready":
            self.start_t, self._confirm_until, self._ended = t, None, False
            return "start"
        if st == "running" and not self.confirming(t):
            self._confirm_until = t + self.CONFIRM_S
            return "confirm"
        # 여기 오면 확인 대기 중에 다시 눌렀거나(running) 이미 끝난 뒤다(finished)
        self.reset()
        return "stop" if st == "running" else "reset"

    def reset(self) -> None:
        self.start_t, self._confirm_until, self._ended = None, None, False

    def poll_end(self, t: float) -> bool:
        """방금 시간이 다 됐으면 한 번만 True."""
        if self.start_t is not None and not self._ended and t >= self.end_t:
            self._ended = True
            return True
        return False


KST = timezone(timedelta(hours=9), "KST")  # 서울 시간. 일광절약시간이 없어 UTC+9 고정


def kst(epoch: float) -> datetime:
    """epoch 초를 서울 시간 datetime으로 바꾼다."""
    return datetime.fromtimestamp(epoch, KST)


def format_time(sec: float) -> str:
    """랩타임 표시 문자열. 60초 이상이면 m:ss.sss."""
    if sec >= 60:
        m, s = divmod(sec, 60)
        return f"{int(m)}:{s:06.3f}"
    return f"{sec:.3f}"

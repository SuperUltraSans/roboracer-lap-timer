"""연결된 모니터 목록 (경기장 큰 화면에 관람용 계측 화면을 띄울 때 쓴다).

Windows에서 '화면 복제'는 모니터 하나로 보이므로, 큰 화면을 따로 쓰려면 '확장'(Win+P)이어야 한다.
좌표는 이 함수를 부른 프로세스의 DPI 인식 상태 기준이다(계측 창 프로세스는 배율이 적용된 논리 px).
추가 패키지 없이 쓰려고 ctypes로 Win32 EnumDisplayMonitors를 직접 부른다.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass


@dataclass
class Monitor:
    """모니터 하나의 위치·크기. x, y는 가상 데스크톱 좌표라 주 모니터 왼쪽·위에 놓이면 음수일 수 있다.

    런처와 계측 창은 dataclass의 ==로 연결이 바뀌었는지 판단한다.
    """

    x: int
    y: int
    width: int
    height: int
    primary: bool


def list_monitors() -> list[Monitor]:
    """주 모니터가 먼저 오도록 정렬한 목록. Windows가 아니거나 알 수 없으면 빈 목록."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    class MONITORINFO(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD)]

    u = ctypes.windll.user32
    u.GetMonitorInfoW.argtypes = [wintypes.HMONITOR, ctypes.POINTER(MONITORINFO)]  # 64비트에서 핸들이 잘리지 않게
    found: list[Monitor] = []

    def add(hmon, _hdc, _rect, _data):
        """EnumDisplayMonitors가 모니터마다 부르는 콜백. True를 돌려줘야 열거를 계속한다."""
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(mi)  # Win32 관례: 구조체 크기를 먼저 채워 넘긴다
        if u.GetMonitorInfoW(hmon, ctypes.byref(mi)):
            r = mi.rcMonitor  # 모니터 전체. rcWork는 작업 표시줄을 뺀 영역이다
            # dwFlags의 1 = MONITORINFOF_PRIMARY
            found.append(Monitor(r.left, r.top, r.right - r.left, r.bottom - r.top, bool(mi.dwFlags & 1)))
        return True

    # 콜백 객체가 호출 도중 사라지면 안 되므로 변수에 담아 둔다
    proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT),
                              wintypes.LPARAM)(add)
    u.EnumDisplayMonitors(None, None, proc, 0)
    return sorted(found, key=lambda m: not m.primary)


def monitor_at(x: float, y: float) -> Monitor | None:
    """점 (x, y)가 들어 있는 모니터. 없으면 None."""
    return next((m for m in list_monitors() if m.x <= x < m.x + m.width and m.y <= y < m.y + m.height), None)


def second_monitor() -> Monitor | None:
    """주 모니터가 아닌 첫 모니터(경기장 큰 화면). 없으면 None."""
    return next((m for m in list_monitors() if not m.primary), None)

"""계측 설정(JSON) 로드/저장.

카메라, 선 좌표, 임계값을 dataclass로 정의하고 JSON 파일과 서로 바꾼다. 보정(calibrate.py)이 선 좌표와 색·차분
임계값을 채워 저장하면 계측이 그대로 읽어 쓴다. 파일에 없는 키는 기본값을 쓰므로, 필드를 새로 추가해도
예전 설정 파일을 그대로 읽을 수 있다.
"""
from __future__ import annotations

import json
import types
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path


@dataclass
class CameraConfig:
    """카메라에 요청할 값. 실제로 열린 값은 camera.CameraInfo에 남는다."""

    device: str = "BRIO"            # 장치 이름 일부(대소문자 무시) 또는 인덱스("1"). 다른 카메라는 보정의 --camera나 런처 카메라 칸으로
    backend: str = "auto"           # auto | msmf | dshow | v4l2
    width: int = 1280               # 요청 해상도(px)
    height: int = 720
    fps: float = 60.0               # USB 2.0 연결의 Brio 4K 최고값(USB 3.0이면 90 가능)
    fourcc: str = "MJPG"            # 압축 형식이라 USB 대역폭 안에서 높은 fps를 낼 수 있다
    # 아래 제어값은 None이면 자동(노출·초점) 또는 건드리지 않음(게인·WB)
    exposure: float | None = -6.0   # Windows: log2(초) 단위, -6 = 1/64 s ≈ 15.6 ms(60fps 프레임 간격 16.7 ms 이내)
                                    # V4L2: 100 µs 단위. 90fps로 쓸 때는 -7(7.8 ms)
    gain: float | None = None       # 드라이버 단위
    focus: float | None = None      # 드라이버 단위
    wb_temperature: float | None = None  # 켈빈


@dataclass
class LineConfig:
    """출발선 위치와 샘플점 배치(geometry.build_layout의 입력)."""

    mode: str = "quad"              # quad: 테이프 네 모서리(호모그래피), polyline: 중심선을 따라 찍은 점
    points: list[list[float]] = field(default_factory=list)  # 영상 좌표 [x, y](px). 보정에서 채운다
    num_samples: int = 64           # 선을 따라 놓는 샘플점 수
    half_width_px: float = 1.0      # polyline 모드에서 테이프 위 샘플의 선 직각 방향 반폭(px)
    side_px: float = 3.0            # 테이프 가장자리에서 이만큼 떨어진 바닥에도 차분 전용 샘플을 둔다(0이면 끔).
                                    # 테이프와 같은 색의 차체가 선을 가려도 바닥 쪽 변화로 잡기 위함


@dataclass
class ColorConfig:
    """테이프 색 범위(HSV). 보정에서 빈 트랙의 테이프 색으로 채운다(detector.auto_color_range)."""

    enabled: bool = True            # 끄면 차분만으로 판정한다
    h_lo: int = 0                   # OpenCV HSV(H 0~179). h_lo > h_hi 이면 0/180 경계를 넘는 범위(빨강 등)
    h_hi: int = 179
    s_lo: int = 0
    s_hi: int = 255
    v_lo: int = 0
    v_hi: int = 255


DIFF_THRESHOLD_MAX = 80.0  # 차분 임계값 상한. 넘으면 어두운 테이프 위의 어두운 차를 놓친다


@dataclass
class DiffConfig:
    """기준 영상과의 차분 판정. 테이프와 같은 색의 차는 색으로 구분되지 않아 이 판정이 잡는다."""

    enabled: bool = True            # 끄면 색만으로 판정한다
    threshold: float = 40.0         # 기준 영상 대비 픽셀별 BGR 유클리드 거리(샘플점 안 최댓값)
    tolerance_px: int = 1           # 기준 영상의 주변 ±tolerance_px 범위 안 값이면 변화 없음으로 본다.
                                    # 덕트·덮개 가장자리 같은 강한 경계 옆에서 1px 흔들림이 오검출되는 것을 막음(0이면 끔)


@dataclass
class DecisionConfig:
    """프레임 판정(detector)과 상태 머신(timing)의 기준.

    clear_ratio와 min_occluded_ratio 사이는 일부러 어느 쪽도 아닌 구간으로 둔다. 값이 경계에서 떨려도 판정이
    온전과 가려짐을 오가지 않게 하기 위함이다. 샘플 64개면 1개 이하가 온전, 4개 이상이면서 3개 연속이 가려짐이다.
    """

    min_occluded_ratio: float = 0.05  # 가려진 샘플점 비율이 이 값 이상이고
    min_run: int = 3                  # 연속으로 가려진 샘플점 수가 이 값 이상이면 "가려짐"
    clear_ratio: float = 0.02         # 가려진 비율이 이 값 이하면 "선 온전"
    arm_frames: int = 5               # 선 온전 상태가 이 프레임 수만큼 이어지면 ARMED
    confirm_frames: int = 3           # 가려짐이 이 프레임 수만큼 이어져야 통과로 인정(기록 시각은 첫 프레임).
                                      # 1프레임짜리 깜빡임 오검출을 막음. 실제 통과는 60fps에서 10프레임 이상 이어짐
    stuck_s: float = 5.0              # "가려짐"이 아닌데 이 시간 넘게 계속 가려진 샘플은 판정에서 잠시 제외(0이면 끔).
                                      # 덕트가 밀려 선 끝을 덮거나 테이프가 오염돼 ARMED가 안 되는 일을 막는다


@dataclass
class TimingConfig:
    """랩 계산과 세션 타이머 설정. 시간은 모두 초 단위다."""

    lockout_s: float = 3.0            # 통과 기록 후 무시 시간(예상 최단 랩보다 짧게)
    long_occlusion_warn_s: float = 2.0  # 선이 이 시간 넘게 계속 가려지면 경고한다(통과 판정과는 무관)
    first_lap_valid: bool = False     # False면 첫 랩(기록 시작부터 잰 정지 출발 랩)을 최고 랩 산정에서 제외
    qualifying_s: float = 360.0       # 예선 세션 타이머(화면의 START 버튼으로 시작)


@dataclass
class RecordConfig:
    """세션 원본 영상 녹화 설정."""

    enabled: bool = True              # 끄면 그 세션은 녹화본으로 다시 판정할 수 없다
    fourcc: str = "MJPG"              # 녹화 코덱
    quality: int = 85                 # 인코딩 품질(0~100)
    out_dir: str = "sessions"         # 상대 경로는 프로그램 폴더(exe 폴더) 기준


@dataclass
class Config:
    """설정 파일 전체. 세션 폴더에도 사본을 남겨 나중에 같은 조건으로 다시 판정할 수 있게 한다."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    line: LineConfig = field(default_factory=LineConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    diff: DiffConfig = field(default_factory=DiffConfig)
    decision: DecisionConfig = field(default_factory=DecisionConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    record: RecordConfig = field(default_factory=RecordConfig)
    reference_image: str = "reference.png"  # 상대 경로는 설정 파일 폴더 기준

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        with open(path, encoding="utf-8") as f:
            return _from_dict(cls, json.load(f))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2)
            f.write("\n")

    def reference_path(self, config_path: str | Path) -> Path:
        """기준 영상 경로. 상대 경로를 설정 파일 폴더 기준으로 풀어, 폴더째 옮겨도 함께 찾게 한다."""
        p = Path(self.reference_image)
        return p if p.is_absolute() else Path(config_path).resolve().parent / p


def _from_dict(cls, data: dict):
    """데이터클래스를 dict에서 만든다. 모르는 키는 무시하고 빠진 키는 기본값을 쓴다."""
    # `from __future__ import annotations` 때문에 필드 타입이 문자열로 저장돼 있어 실제 타입으로 되돌린다
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        tp = hints[f.name]
        if is_dataclass(tp) and isinstance(value, dict):
            value = _from_dict(tp, value)
        elif value is not None:
            value = _coerce(tp, value)
        kwargs[f.name] = value
    return cls(**kwargs)


def _coerce(tp, value):
    """JSON 값을 필드 타입에 맞춘다(float 필드에 적힌 60을 60.0으로 등). `float | None`은 float로 본다."""
    args = typing.get_args(tp)
    if isinstance(tp, types.UnionType) or typing.get_origin(tp) is typing.Union:
        tp = next(a for a in args if a is not type(None))
    if tp in (int, float, str, bool):
        return tp(value)
    return value

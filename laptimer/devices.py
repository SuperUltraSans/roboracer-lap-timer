"""카메라 장치 열거와 Brio 모델 식별.

- Windows MSMF: OpenCV와 같은 방식(MFEnumDeviceSources)으로 열거하므로 인덱스가 OpenCV와 일치한다.
- Windows DirectShow: pygrabber가 있으면 장치 이름과 지원 포맷을 조회한다.
- Linux V4L2: /sys/class/video4linux 의 이름을 읽는다.

같은 카메라라도 백엔드마다 번호가 다를 수 있으므로, 번호는 그 번호를 얻은 백엔드로 카메라를 열 때만 쓴다.
모델 식별이 필요한 이유: 이름이 비슷한 Brio라도 모델과 USB 연결에 따라 낼 수 있는 최고 fps가 다르다.
"""
from __future__ import annotations

import re
import subprocess
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass
class VideoDevice:
    """카메라 장치 하나. index는 cv2.VideoCapture에 넘기는 번호, vid·pid는 USB 제조사·제품 ID(대문자 16진수 4자리)."""

    index: int
    name: str
    path: str = ""          # Windows: symbolic link, Linux: /dev/videoN
    vid: str | None = None
    pid: str | None = None


@dataclass
class ModelInfo:
    """제품 사양표로 추정한 모델 정보. 실제로 나오는 fps는 probe_camera로 재 봐야 안다."""

    model: str
    best_mode: str           # 공식 사양상 최고 fps 모드
    best_fps: float
    note: str = ""


def default_backend() -> str:
    """이 OS에서 기본으로 쓸 OpenCV 캡처 백엔드 이름."""
    if sys.platform == "win32":
        return "msmf"
    if sys.platform.startswith("linux"):
        return "v4l2"
    return "any"


def list_devices(backend: str) -> list[VideoDevice]:
    """backend에 맞는 방식으로 장치를 열거한다. 실패하면 경고만 출력하고 빈 목록을 돌려준다."""
    backend = default_backend() if backend == "auto" else backend
    try:
        if backend == "msmf":
            return list_msmf_devices()
        if backend == "dshow":
            return list_dshow_devices()
        if backend == "v4l2":
            return list_v4l2_devices()
    except Exception as e:  # 열거 실패는 인덱스 직접 지정으로 우회할 수 있으므로 치명적이지 않다
        print(f"[경고] 장치 열거 실패({backend}): {e}", file=sys.stderr)
    return []


def resolve_device(spec: str | int, backend: str) -> tuple[int, VideoDevice | None]:
    """'1' 같은 인덱스나 'BRIO' 같은 이름 일부로 장치를 찾는다.

    (번호, 장치 정보)를 돌려준다. 번호로 지정했는데 열거 결과에 없으면 장치 정보는 None이고, 그래도 그 번호로 열어 볼 수 있다.
    """
    devices = list_devices(backend)
    spec = str(spec).strip()
    if spec.isdigit():
        idx = int(spec)
        return idx, next((d for d in devices if d.index == idx), None)
    matches = [d for d in devices if spec.lower() in d.name.lower()]
    if not matches:
        names = ", ".join(f"{d.index}:{d.name}" for d in devices) or "(없음)"
        raise LookupError(f"'{spec}' 이름의 카메라를 찾지 못했습니다. 연결된 장치: {names}")
    return matches[0].index, matches[0]


# ---------------------------------------------------------------- Windows Media Foundation
# OpenCV MSMF 백엔드와 같은 열거 순서를 얻으려고 MF API를 부른다. 추가 패키지 없이 쓰려고
# ctypes로 COM 객체의 함수 표(vtable)를 직접 호출한다.

def _guid(s: str):
    """GUID 문자열을 COM에 넘길 16바이트 구조체로 바꾼다(bytes_le가 Windows GUID의 메모리 배치다)."""
    import ctypes

    class GUID(ctypes.Structure):
        _fields_ = [("data", ctypes.c_ubyte * 16)]

    g = GUID()
    ctypes.memmove(ctypes.byref(g), uuid.UUID(s).bytes_le, 16)
    return g


# Windows SDK(mfidl.h)에 정의된 속성 GUID
_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE = "c60ac5fe-252a-478f-a0ef-bc8fa5f7cad3"
_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID = "8ac3587a-4ae7-42d8-99e0-0a6013eef90f"
_MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME = "60d0e559-52f8-4fa2-bbce-acdb34a8ec01"
_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK = "58f0aad8-22bf-4f8a-bb3d-d2c4978c6e2f"
_MF_VERSION = 0x00020070  # MF_VERSION(mfapi.h): SDK 버전 0x0002, API 버전 0x0070

# IMFAttributes vtable 순서 (mfobjects.h)
# IUnknown 메서드 3개(0~2) 뒤에 선언 순서대로 이어진다. IMFActivate도 IMFAttributes를 상속해 번호가 같다
_VT_RELEASE = 2
_VT_GET_ALLOCATED_STRING = 13
_VT_SET_GUID = 24


def list_msmf_devices() -> list[VideoDevice]:
    """Media Foundation으로 비디오 캡처 장치를 열거한다. 목록 순서가 곧 OpenCV MSMF의 번호다."""
    import ctypes
    from ctypes import HRESULT, POINTER, WINFUNCTYPE, byref, c_uint32, c_void_p

    def method(obj, index, restype, *argtypes):
        """COM 객체의 index번 메서드를 함수로 꺼낸다. restype이 HRESULT면 ctypes가 실패 코드를 OSError로 던진다."""
        vtbl = ctypes.cast(obj, POINTER(POINTER(c_void_p))).contents
        fn = WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[index])
        return lambda *a: fn(obj, *a)

    ole32 = ctypes.WinDLL("ole32")
    mfplat = ctypes.WinDLL("mfplat")
    mf = ctypes.WinDLL("mf")
    # comtypes(pygrabber)·OpenCV DSHOW와 같은 STA로 맞춘다. 이미 초기화돼 있으면 실패해도 무시
    ole32.CoInitializeEx(None, 2)  # 2 = COINIT_APARTMENTTHREADED
    hr = mfplat.MFStartup(_MF_VERSION, 0)
    if hr < 0:
        raise OSError(f"MFStartup 실패 0x{hr & 0xFFFFFFFF:08X}")
    devices: list[VideoDevice] = []
    attr = c_void_p()
    try:
        if mfplat.MFCreateAttributes(byref(attr), 1) < 0:
            raise OSError("MFCreateAttributes 실패")
        # 열거 대상을 비디오 캡처 장치로 지정한다(MFEnumDeviceSources의 필수 속성)
        method(attr, _VT_SET_GUID, HRESULT, c_void_p, c_void_p)(
            byref(_guid(_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE)),
            byref(_guid(_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID)))
        # IMFActivate* 배열을 받는다. 각 항목은 Release, 배열 자체는 CoTaskMemFree로 돌려줘야 한다
        pp = POINTER(c_void_p)()
        count = c_uint32()
        hr = mf.MFEnumDeviceSources(attr, byref(pp), byref(count))
        if hr < 0:
            raise OSError(f"MFEnumDeviceSources 실패 0x{hr & 0xFFFFFFFF:08X}")
        for i in range(count.value):
            act = c_void_p(pp[i])
            get_str = method(act, _VT_GET_ALLOCATED_STRING, HRESULT, c_void_p, c_void_p, c_void_p)

            def read(key: str) -> str:
                """문자열 속성 하나를 읽는다. 없으면 빈 문자열. 버퍼는 COM이 할당하므로 CoTaskMemFree로 푼다."""
                buf, n = c_void_p(), c_uint32()
                try:
                    get_str(byref(_guid(key)), byref(buf), byref(n))
                except OSError:
                    return ""
                s = ctypes.wstring_at(buf.value)
                ole32.CoTaskMemFree(buf)
                return s

            name = read(_MF_DEVSOURCE_ATTRIBUTE_FRIENDLY_NAME)
            link = read(_MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_SYMBOLIC_LINK)
            # 심볼릭 링크 안에 USB ID가 들어 있다. 예: \\?\usb#vid_046d&pid_085e&mi_00#...
            m = re.search(r"vid_([0-9a-f]{4})&pid_([0-9a-f]{4})", link, re.I)
            devices.append(VideoDevice(i, name, link,
                                       m.group(1).upper() if m else None,
                                       m.group(2).upper() if m else None))
            method(act, _VT_RELEASE, ctypes.c_ulong)()
        ole32.CoTaskMemFree(pp)
    finally:
        if attr:
            method(attr, _VT_RELEASE, ctypes.c_ulong)()
        mfplat.MFShutdown()
    return devices


# ---------------------------------------------------------------- DirectShow (pygrabber)

def list_dshow_devices() -> list[VideoDevice]:
    """DirectShow 장치 목록(pygrabber 필요). 번호와 이름만 채운다. 번호는 MSMF와 다를 수 있다."""
    from pygrabber.dshow_graph import FilterGraph

    return [VideoDevice(i, n) for i, n in enumerate(FilterGraph().get_input_devices())]


def list_dshow_formats(index: int) -> list[dict]:
    """DirectShow가 알려주는 포맷 목록. fps는 [최저, 최고]로 정렬해 돌려준다."""
    from pygrabber.dshow_graph import FilterGraph

    g = FilterGraph()
    g.add_video_input_device(index)
    out = []
    for f in g.get_input_device().get_formats():
        lo, hi = sorted((f["min_framerate"], f["max_framerate"]))
        out.append({"format": f["media_type_str"], "width": f["width"], "height": f["height"],
                    "fps_min": round(lo, 2), "fps_max": round(hi, 2)})
    return out


# ---------------------------------------------------------------- Linux V4L2

def list_v4l2_devices() -> list[VideoDevice]:
    """sysfs를 읽어 V4L2 장치를 열거한다."""
    devices = []
    # 이름순이면 video10이 video2 앞에 오므로 번호로 정렬한다
    for node in sorted(Path("/sys/class/video4linux").glob("video*"),
                       key=lambda p: int(p.name[5:]) if p.name[5:].isdigit() else 0):
        name = (node / "name").read_text().strip() if (node / "name").exists() else node.name
        vid = pid = None
        # device는 USB 인터페이스이므로 한 단계 위(USB 장치)의 uevent를 본다.
        # PRODUCT=vid/pid/버전은 앞의 0을 뺀 16진수라 4자리로 채운다
        uevent = node / "device" / ".." / "uevent"
        if uevent.exists():
            m = re.search(r"PRODUCT=([0-9a-f]+)/([0-9a-f]+)/", uevent.read_text(), re.I)
            if m:
                vid, pid = m.group(1).upper().zfill(4), m.group(2).upper().zfill(4)
        devices.append(VideoDevice(int(node.name[5:]), name, f"/dev/{node.name}", vid, pid))
    return devices


# ---------------------------------------------------------------- 모델 식별

def identify_model(dev: VideoDevice) -> ModelInfo | None:
    """제품 사양표 기준으로 Brio 계열 모델을 추정한다."""
    name = dev.name.lower()
    # 'mx brio'도 'brio'를 포함하므로 구체적인 이름부터 검사한다. 046D는 Logitech의 USB 제조사 ID
    if "mx brio" in name:
        return ModelInfo("MX Brio", "1080p 60fps", 60, "공식 사양에 90fps 모드 없음")
    if re.search(r"brio\s*50\d", name):
        return ModelInfo("Brio 500 계열", "720p 60fps", 60, "1080p는 30fps")
    if re.search(r"brio\s*[13]0\d", name):
        return ModelInfo("Brio 100/300 계열(보급형)", "30fps", 30)
    if (dev.vid, dev.pid) == ("046D", "085E") or re.search(r"\bbrio\b(\s*(4k|stream|ultra))?\s*$", name):
        return ModelInfo("원조 Brio 4K (V-U0040, PID 085E)", "720p 90fps", 90,
                         "90fps는 USB 3.0(SuperSpeed) 연결에서만 노출됨")
    return None


def windows_usb_link(vid: str, pid: str) -> str | None:
    """USB 장치가 xHCI의 어느 포트(HS=USB2 / SS=USB3)에 붙었는지 ACPI 경로로 추정한다."""
    if sys.platform != "win32" or not vid or not pid:
        return None
    # 고속 모드는 USB3 연결에서만 나오는 카메라가 있어 확인한다.
    # PowerShell을 새로 띄워 몇 초 걸리므로 런처는 작업 스레드에서 부른다
    ps = (f"Get-PnpDevice -PresentOnly | Where-Object {{ $_.InstanceId -match '^USB\\\\VID_{vid}&PID_{pid}\\\\' }} | "
          "ForEach-Object { (Get-PnpDeviceProperty -InstanceId $_.InstanceId "
          "-KeyName DEVPKEY_Device_LocationPaths).Data }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    # 위치 경로의 마지막 ACPI 이름이 HSnn이면 USB2 포트, SSnn이면 USB3 포트다.
    # 제조사 관례일 뿐이라 이름이 다른 PC에서는 알 수 없음(None)이 된다
    if re.search(r"#ACPI\(SS\w*\)\s*$", out, re.M):
        return "USB 3.x (SuperSpeed 포트)"
    if re.search(r"#ACPI\(HS\w*\)\s*$", out, re.M):
        return "USB 2.0 (High-Speed 포트)"
    return None

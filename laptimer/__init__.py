"""RoboRacer 예선 랩타임 계측 패키지.

프레임 하나가 지나가는 순서는 다음과 같다.
  camera    카메라에서 프레임과 타임스탬프를 받는다(또는 녹화 영상을 재생한다).
  detector  geometry가 정한 샘플점을 읽어 출발선이 가려졌는지 판정한다.
  timing    판정을 상태 머신에 넣어 통과 시각과 랩타임을 낸다.
  recorder  영상, 프레임별 타임스탬프, 통과·랩 기록을 세션 폴더에 남긴다.

realign은 계측을 멈추지 않고 밀린 카메라에 선을 다시 맞추고, error_model은 카메라 위치에 따른 시차 오차를 계산한다.
config는 설정 파일, paths는 프로그램 폴더, devices는 카메라 장치 검색, launcher는 런처 창,
ui와 monitors는 화면 표시, web은 중계 페이지를 맡는다.
"""
import os

# MSMF 하드웨어 변환을 켜 두면 카메라 열기에 수십 초가 걸린다(Brio 실측 27.5초 → 끄면 0.2초).
# cv2를 import하기 전에 설정해야 하므로 진입 스크립트는 laptimer를 cv2보다 먼저 import한다.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

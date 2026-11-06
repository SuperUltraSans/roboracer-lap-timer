# 사용한 패키지의 라이선스

아래 패키지는 이 저장소에 들어 있지 않고, 설치할 때 `pip`이 받아 옵니다. 각 패키지에는 해당 패키지의 라이선스가 적용됩니다.

| 패키지 | 용도 | 라이선스 |
|---|---|---|
| [opencv-python](https://pypi.org/project/opencv-python/) | 영상 캡처, 영상 처리, 화면 표시 | OpenCV는 Apache-2.0, 패키징은 MIT. 함께 들어 있는 FFmpeg는 LGPL-2.1 |
| [NumPy](https://pypi.org/project/numpy/) | 배열 계산 | BSD-3-Clause 등 |
| [pygrabber](https://pypi.org/project/pygrabber/) | Windows 카메라 장치 이름 조회 | MIT |
| [comtypes](https://pypi.org/project/comtypes/) | pygrabber가 사용 | MIT |
| [PyInstaller](https://pypi.org/project/pyinstaller/) (선택) | exe 빌드 | GPL-2.0-or-later, 부트로더 예외 |

## exe를 배포할 때

`build_exe.ps1`로 만든 exe 폴더에는 위 패키지와 함께 Python(PSF-2.0), OpenSSL(Apache-2.0), Tcl/Tk도 들어갑니다. 지금 빌드 스크립트는 일부 라이선스 파일을 넣지 않으므로, exe를 배포하려면 다음을 직접 챙겨야 합니다.

- 이 저장소의 `LICENSE`와 이 문서를 함께 넣습니다.
- 가상환경의 `cv2/LICENSE.txt`, `cv2/LICENSE-3RD-PARTY.txt`를 함께 넣습니다.
- 가상환경 `Lib/site-packages`의 `numpy-*.dist-info`, `pygrabber-*.dist-info`, `comtypes-*.dist-info` 안에 있는 라이선스 파일을 함께 넣습니다.
- Python 설치 폴더의 `LICENSE.txt`를 함께 넣습니다.
- `cv2/opencv_videoio_ffmpeg*.dll`은 FFmpeg입니다. [FFmpeg의 안내](https://www.ffmpeg.org/legal.html)에 따라 출처를 표시하고 소스 코드를 제공합니다.

소스 코드만 배포할 때는 해당하지 않습니다.

## 예시 영상

`docs/demo.gif`, `docs/demo.mp4`는 실제 경기 녹화로, `LICENSE`의 MIT 라이선스 대상이 아닙니다. 이 저장소를 설명하려고 넣었으며 다른 곳에 다시 쓸 권리는 주지 않습니다.

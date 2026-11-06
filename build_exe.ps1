# exe 빌드: .\build_exe.ps1   (프로젝트 폴더에서 실행)
# 결과: RoboRacer_Lap_Timer\RoboRacer_Lap_Timer.exe  (폴더째 복사해서 쓰는 방식. 설정·기준 영상·세션도 이 폴더에 저장됨)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
$app = "RoboRacer_Lap_Timer"

# 이미 있는 앱 폴더의 설정·기준 영상·세션은 보존한다
$keep = Join-Path $env:TEMP "laptimer_keep_$(Get-Random)"
if (Test-Path $app) {
    New-Item -ItemType Directory $keep | Out-Null
    foreach ($n in "config.json", "reference.png", "calibration_check.png", "sessions", "logs") {
        if (Test-Path "$app\$n") { Move-Item "$app\$n" $keep }
    }
}

# PyInstaller는 진행 로그를 stderr로 내므로, 이 구간만 오류 중단을 끄고 종료 코드로 판단한다
$ErrorActionPreference = "Continue"
& $py -m PyInstaller app.py --name $app --windowed --noconfirm --clean `
    --distpath . --workpath build --specpath build `
    --paths . --hidden-import pygrabber.dshow_graph --exclude-module pytest --exclude-module tests 2>&1 |
    ForEach-Object { "$_" } | Select-String -Pattern "ERROR|WARNING: (Hidden import|lib not found)|Build complete"
$ErrorActionPreference = "Stop"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 실패" }

if (Test-Path $keep) {
    Get-ChildItem $keep | Move-Item -Destination $app
    Remove-Item $keep -Recurse
} else {
    # 처음 빌드: 현재 보정 결과를 앱 폴더로 복사
    foreach ($n in "config.json", "reference.png") { if (Test-Path $n) { Copy-Item $n $app } }
}

# 프로젝트 폴더에 바로가기.
# Windows 스마트 앱 컨트롤이 서명 없는 exe를 막는 PC에서도 쓸 수 있도록, 서명된 pythonw.exe(콘솔 창 없음)로
# 같은 런처를 띄우고 설정·세션은 앱 폴더를 쓰게 한다. exe는 스마트 앱 컨트롤이 꺼진 PC에서 그대로 쓸 수 있다.
$lnk = Join-Path $PSScriptRoot "RoboRacer 랩타임 계측.lnk"
$sh = New-Object -ComObject WScript.Shell
$s = $sh.CreateShortcut($lnk)
$appDir = (Resolve-Path $app).Path
$s.TargetPath = (Resolve-Path ".venv\Scripts\pythonw.exe").Path
$s.Arguments = "`"$(Join-Path $PSScriptRoot 'app.py')`" --app-dir `"$appDir`""
$s.WorkingDirectory = $appDir
$s.Save()
Write-Host "완료: $((Resolve-Path "$app\$app.exe").Path)"

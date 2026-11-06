"""세션 기록 분석: 프레임 간격·드롭, 가려짐 구간과 기록된 통과의 대조.

python analyze_session.py sessions/<세션>

기록되지 않은 가려짐 구간(LOCKOUT 중 다른 차량, 사람, 그림자 등)을 찾아 영상 프레임 번호와 함께 보여준다.
세션 폴더의 CSV만 읽으므로 카메라·영상 없이 돌아간다. 이상한 구간은 표시된 프레임 번호로 video.avi에서 확인한다.
"""
from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path

MERGE_GAP_S = 0.3   # 이보다 짧게 끊긴 가려짐은 같은 구간으로 본다


def main() -> None:
    """frames.csv로 프레임 통계를 내고, 가려짐 구간을 crossings.csv의 통과와 대조해 출력한다."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    a = ap.parse_args()
    d = Path(a.session)
    with open(d / "frames.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("frames.csv가 비어 있습니다.")
    dts = [float(r["dt_ms"]) for r in rows if r["dt_ms"]]  # 첫 프레임은 이전 프레임이 없어 칸이 비어 있다
    dur = float(rows[-1]["t_s"]) - float(rows[0]["t_s"])
    print(f"프레임 {len(rows)}개, {dur:.2f}초, 평균 {(len(rows) - 1) / dur:.2f} fps")
    print(f"프레임 간격 ms: 중앙값 {statistics.median(dts):.3f}, 최소 {min(dts):.3f}, 최대 {max(dts):.3f}")
    # rec_idx -1: 영상에 없는 프레임(원본 녹화를 껐거나 녹화 대기열이 가득 찬 경우)
    print(f"드롭 추정 {sum(int(r['dropped']) for r in rows)}프레임, "
          f"영상에 없는 프레임 {sum(1 for r in rows if r['rec_idx'] == '-1')}개")

    crossings = []
    if (d / "crossings.csv").exists():
        with open(d / "crossings.csv", encoding="utf-8") as f:
            crossings = list(csv.DictReader(f))
    if rows[0]["occluded"] == "":  # record.py 녹화는 판정이 없어 이 칸이 비어 있다
        print("판정 기록이 없는 원본 녹화입니다(lap_timer.py --video 로 재생 판정하세요).")
        return
    cross_frames = {int(c["frame_idx"]): c for c in crossings}

    # 가려진 프레임을 구간으로 묶는다. 차량 한 대가 지나는 동안 판정이 잠깐 끊겨도 한 구간이 되게 한다
    episodes = []
    for r in rows:
        if r["occluded"] != "1":
            continue
        f, t = int(r["frame_idx"]), float(r["t_s"])
        if episodes and t - episodes[-1]["t1"] < MERGE_GAP_S:
            episodes[-1].update(f1=f, t1=t, n=episodes[-1]["n"] + 1)
        else:
            episodes.append({"f0": f, "t0": t, "f1": f, "t1": t, "n": 1, "state": r["state"],
                             "rec": r["rec_idx"]})
    print(f"\n가려짐 구간 {len(episodes)}개, 기록된 통과 {len(crossings)}회")
    missed = 0
    for e in episodes:
        # 구간 안에 통과가 없으면 판정이 통과로 세지 않은 가려짐이다
        hit = [c for f, c in cross_frames.items() if e["f0"] <= f <= e["f1"]]
        tag = f"통과 #{hit[0]['n']}" + (" (무효)" if hit[0]["void"] == "1" else "") + \
            (" (기록 시작 = 첫 랩 출발)" if hit[0].get("rec_start") == "1" else "") if hit else \
            f"<-- 기록 안 됨 (시작 시 상태 {e['state']})"
        missed += not hit
        print(f"  frame {e['f0']:6d}~{e['f1']:6d} (영상 {e['rec']:>6}) 지속 {e['t1'] - e['t0']:5.2f}s  {tag}")
    print(f"\n기록 안 된 가려짐 구간 {missed}개")
    if (d / "summary.txt").exists():
        print("\n" + (d / "summary.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

"""중계용 웹 페이지: 같은 네트워크의 브라우저로 지금 경기의 기록을 실시간으로 본다.

계측 루프가 publish()로 넘긴 상태를 브라우저가 0.25초마다 /state(JSON)로 가져간다. 계측 루프는 웹 요청을
기다리지 않고, 웹 서버 스레드는 타이머 객체를 건드리지 않는다(넘겨받은 JSON만 보낸다).
페이지는 외부 파일·인터넷 없이 이 모듈 안의 HTML 하나로 동작한다(경기장에 인터넷이 없어도 됨).
/state의 내용은 lap_timer.py의 publish_web()이 만들고, 그중 경기 기록(run) 부분이 run_state()다.
"""
from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .timing import Lap, LapTimer, best_of, format_time


def lap_brief(lap: Lap | None) -> dict | None:
    """랩 하나를 브라우저에 보낼 짧은 dict로 바꾼다. 랩이 없으면 None."""
    return None if lap is None else {"n": lap.n, "time": round(lap.time, 6), "text": format_time(lap.time)}


def run_state(timer: LapTimer, t: float) -> dict:
    """지금 기록 중인 경기의 상태: 랩 목록, LAST·BEST, 지금 도는 랩의 경과 시간(lap_running)."""
    laps = timer.laps()
    best = best_of(laps)  # 이 목록의 객체라 is로 견줄 수 있다(laps()를 다시 부르면 새 객체가 되어 어긋난다)
    valid = timer.valid_crossings()
    rows = []
    for lap in laps:
        marks = (["★ 최고"] if lap is best else []) + (["S 정지 출발(제외)"] if not lap.counted else []) + \
                (["T 예선 종료 후"] if lap.after_time_up else [])
        rows.append({"n": lap.n, "text": format_time(lap.time), "best": lap is best, "counted": lap.counted,
                     "diff": f"{lap.time - best.time:+.3f}" if best and lap is not best else "",
                     "mark": " · ".join(marks)})
    return {"state": timer.state.value, "lap_running": round(t - valid[-1].t, 3) if valid else None,
            "lap_no": len(laps) + 1, "last": lap_brief(laps[-1] if laps else None), "best": lap_brief(best),
            "laps": rows}


class LiveServer:
    """중계용 웹 서버. port가 쓰이고 있으면 다음 번호를 시도한다(0이면 빈 포트 아무거나).
    host가 0.0.0.0이면 다른 기기에서 접속할 수 있다(Windows 방화벽 허용 필요). 127.0.0.1은 이 PC에서만."""

    def __init__(self, port: int = 8080, tries: int = 10, host: str = "0.0.0.0"):
        # publish() 전에 보낼 값. 페이지는 run 키가 없으면 연결 표시만 하고 기록 화면은 그대로 둔다
        self._state = b'{"waiting": true}'
        srv = self  # Handler 안의 self는 요청 객체이므로 서버를 따로 붙잡아 둔다

        class Handler(BaseHTTPRequestHandler):
            """페이지와 상태만 내준다. 파일을 읽지 않으므로 설정·세션 파일은 밖으로 나가지 않는다."""

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/state":
                    body, ctype = srv._state, "application/json; charset=utf-8"
                elif path in ("/", "/index.html"):
                    body, ctype = PAGE, "text/html; charset=utf-8"
                else:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")  # 브라우저가 옛 기록을 캐시에서 보여 주지 않게 한다
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):  # 요청마다 찍히면 런처 로그 칸이 넘친다
                pass

        class Server(ThreadingHTTPServer):
            # Windows에서 SO_REUSEADDR를 켜면 이미 쓰는 포트에도 bind가 성공해 다른 프로그램과 겹친다
            allow_reuse_address = False
            daemon_threads = True  # 연결이 열려 있어도 프로그램 종료를 막지 않게 한다

        last_error = None
        for p in (range(port, port + tries) if port else [0]):
            try:
                self.httpd = Server((host, p), Handler)
                break
            except OSError as e:
                last_error = e
        else:
            # for-else: break 없이 끝남 = 모든 포트 실패
            raise OSError(f"웹 페이지 포트 {port}~{port + tries - 1}을 모두 쓸 수 없습니다: {last_error}")
        # port=0이면 OS가 고른 실제 번호를 여기서 알게 된다
        self.host, self.port = host, self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, name="web", daemon=True).start()

    def publish(self, state: dict) -> None:
        """계측 루프가 부른다. JSON bytes를 만들어 통째로 바꿔치기하므로 서버 스레드는 락 없이도 온전한 값만 읽는다."""
        self._state = json.dumps(state, ensure_ascii=False).encode("utf-8")

    def urls(self) -> list[str]:
        """다른 기기에서 열 주소들(이 PC의 네트워크 주소마다 하나)."""
        ips = local_ips() if self.host == "0.0.0.0" else [self.host]
        return [f"http://{ip}:{self.port}" for ip in ips] or [f"http://localhost:{self.port}"]

    def close(self) -> None:
        """서버를 멈춘다. serve_forever 루프를 먼저 세우고(shutdown) 그다음 소켓을 닫는다(server_close)."""
        self.httpd.shutdown()
        self.httpd.server_close()


def local_ips() -> list[str]:
    """이 PC의 IPv4 주소들. 다른 기기가 접속할 수 있을 법한 주소가 앞에 오게 127.x와 169.254.x(자동 할당)를 뒤로 보낸다."""
    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
    except OSError:
        return []
    return sorted({i[4][0] for i in infos} - {""}, key=lambda ip: (ip.startswith(("127.", "169.254.")), ip))


# 브라우저에 보내는 페이지 전체(HTML·CSS·JS). /state를 0.25초마다 받아 화면을 고치고(poll → render),
# 받는 사이의 현재 랩·남은 시간은 브라우저 시계로 흘려 보낸다(tick). 시각의 기준은 언제나 계측 PC가 보낸 값이다.
PAGE = """<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RoboRacer 실시간 기록</title>
<style>
:root{--bg:#101318;--card:#1a1f26;--tile:#141920;--line:#2b323c;--fg:#f3f5f8;--dim:#98a2b0;
--green:#4ade80;--yellow:#facc15;--red:#f87171;--orange:#fb923c;--blue:#7dd3fc}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font-family:"Malgun Gothic","맑은 고딕","Segoe UI",sans-serif}
.num{font-variant-numeric:tabular-nums;font-family:"Segoe UI","Malgun Gothic",sans-serif}
header{display:flex;align-items:center;gap:18px;padding:12px 22px;border-bottom:1px solid var(--line)}
h1{font-size:20px;margin:0}
#clock{font-size:18px;color:var(--blue)}
#conn{margin-left:auto;font-size:14px;color:var(--dim)}
#conn::before{content:"\\25CF  "}
#conn.ok::before{color:var(--green)} #conn.bad::before{color:var(--red)} #conn.bad{color:var(--red)}
main{padding:16px 22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 20px;min-width:0}
.label{font-size:13px;color:var(--dim)}
#team{font-size:52px;font-weight:800;line-height:1.15;margin:4px 0 8px;overflow-wrap:anywhere}
#rec{display:inline-block;font-size:14px;font-weight:700;padding:3px 12px;border-radius:999px}
.rec-on{background:#7f1d1d;color:#fecaca} .rec-off{background:#3a2c17;color:#fdba74}
.tiles{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin-top:14px}
@media (max-width:1100px){.tiles{grid-template-columns:repeat(2,minmax(0,1fr))}}
.tile{background:var(--tile);border:1px solid var(--line);border-radius:8px;padding:10px 14px}
.big{font-size:62px;font-weight:700;line-height:1.1}
table{width:100%;border-collapse:collapse;margin-top:6px;table-layout:fixed}
th:nth-child(1){width:10%} th:nth-child(2),th:nth-child(3){width:18%}
th,td{padding:7px 8px;text-align:left;border-bottom:1px solid var(--line);font-size:18px}
th{font-size:13px;color:var(--dim);font-weight:400}
.r{text-align:right}
tr.best td{color:var(--green)} tr.excl td{color:var(--dim)}
#lapBox{max-height:calc(100vh - 330px);min-height:180px;overflow:auto;margin-top:16px}
.flash{animation:fl 1.5s ease-out}
@keyframes fl{from{background:#166534}to{background:var(--tile)}}
.note{font-size:12px;color:var(--dim);margin-top:10px}
.empty td{color:var(--dim);text-align:center}
</style></head>
<body>
<header><h1>RoboRacer 예선 실시간 기록</h1><span id="clock" class="num"></span><span id="conn" class="bad">연결 중...</span></header>
<main>
<section class="card">
  <div class="label" id="teamLabel">지금 주행</div>
  <div id="team">-</div>
  <span id="rec" class="rec-off">대기</span>
  <div class="tiles">
    <div class="tile"><div class="label" id="curLabel">현재 랩</div><div class="big num" id="cur">-</div></div>
    <div class="tile"><div class="label">예선 남은 시간</div><div class="big num" id="qual">-</div></div>
    <div class="tile" id="lastTile"><div class="label" id="lastLabel">LAST</div><div class="big num" id="last">-</div></div>
    <div class="tile"><div class="label" id="bestLabel">BEST</div><div class="big num" id="best" style="color:var(--green)">-</div></div>
  </div>
  <div id="lapBox">
    <div class="label" id="lapsLabel">랩 기록 (최신이 위)</div>
    <table><thead><tr><th>랩</th><th class="r">시간</th><th class="r">BEST 대비</th><th>비고</th></tr></thead>
    <tbody id="lapRows"></tbody></table>
  </div>
  <div class="note">첫 랩(기록 시작부터 잰 정지 출발 랩, S)은 BEST에서 제외 · T = 예선 시간이 끝난 뒤에 끝난 랩</div>
</section>
</main>
<script>
const $ = id => document.getElementById(id);
const CLOCK = new Intl.DateTimeFormat("en-GB", {timeZone: "Asia/Seoul", hour: "2-digit", minute: "2-digit",
                                                second: "2-digit", hour12: false});
let st = null, at = 0, okAt = 0, lapKey = "", lastKey = null;
function fmt(s, d) {
  if (s == null) return "-";
  if (s < 60) return s.toFixed(d);
  const m = Math.floor(s / 60);
  return m + ":" + (s - m * 60).toFixed(d).padStart(d + 3, "0");
}
function mmss(sec) {
  const s = Math.max(0, Math.ceil(sec - 1e-9));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}
function row(cells, cls) {
  const tr = document.createElement("tr");
  if (cls) tr.className = cls;
  for (const [text, c] of cells) {
    const td = document.createElement("td");
    td.textContent = text;
    if (c) td.className = c;
    tr.appendChild(td);
  }
  return tr;
}
function empty(text, n) {
  const tr = document.createElement("tr"); tr.className = "empty";
  const td = document.createElement("td"); td.colSpan = n; td.textContent = text; tr.appendChild(td);
  return tr;
}
function render() {
  const recOn = st.rec === "recording" || st.rec === "confirm";
  const run = st.run;
  $("teamLabel").textContent = recOn ? "지금 주행" : "대기 중 · 다음 팀";
  $("team").textContent = recOn ? (st.team || "(팀 이름 없음)") : (st.next_team || "(아직 안 정함)");
  $("rec").textContent = recOn ? "● 기록 중" : "대기";
  $("rec").className = recOn ? "rec-on" : "rec-off";
  $("last").textContent = run && run.last ? run.last.text : "-";
  $("lastLabel").textContent = "LAST" + (run && run.last ? " · L" + run.last.n : "");
  $("best").textContent = run && run.best ? run.best.text : "-";
  $("bestLabel").textContent = "BEST" + (run && run.best ? " · L" + run.best.n : "");
  const lk = run && run.last ? (st.session + "/" + run.last.n) : null;
  if (lk && lastKey !== null && lk !== lastKey) {
    const t = $("lastTile"); t.classList.remove("flash"); void t.offsetWidth; t.classList.add("flash");
  }
  lastKey = lk;
  const laps = run ? run.laps : [];
  const k1 = JSON.stringify(laps) + recOn;
  if (k1 !== lapKey) {
    lapKey = k1;
    $("lapRows").replaceChildren(...(laps.length ? laps.slice().reverse().map(l =>
      row([["L" + l.n], [l.text, "r num"], [l.diff, "r num"], [l.mark]], l.best ? "best" : (l.counted ? "" : "excl")))
      : [empty(recOn ? "아직 완주한 랩이 없습니다" : "대기 중 — REC START를 누르면 이 경기의 기록이 나옵니다", 4)]));
  }
}
function tick() {
  if (st && st.run !== undefined) {
    const dt = (performance.now() - at) / 1000;
    const run = st.run;
    const going = run && run.lap_running != null;
    $("curLabel").textContent = going ? "현재 랩 · L" + run.lap_no : "현재 랩";
    $("cur").textContent = going ? fmt(run.lap_running + dt, 1) : "-";
    const q = st.qualifying;
    let text = "-", color = "";
    if (q.state === "ready") { text = mmss(q.duration); color = "var(--dim)"; }
    else if (q.state === "running") {
      const r = Math.max(0, q.remaining - dt);
      text = mmss(r); color = r <= 10 ? "var(--red)" : r <= 60 ? "var(--yellow)" : "var(--green)";
    } else { text = "TIME UP"; color = "var(--red)"; }
    $("qual").textContent = text; $("qual").style.color = color;
    $("clock").textContent = "서울 " + CLOCK.format(new Date((st.wall + dt) * 1000));
  }
  const c = $("conn"), age = (Date.now() - okAt) / 1000;
  if (okAt && age < 2) { c.className = "ok"; c.textContent = "실시간 연결됨"; }
  else { c.className = "bad"; c.textContent = okAt ? "연결 끊김 (계측 노트북·와이파이 확인)" : "연결 중..."; }
  requestAnimationFrame(tick);
}
async function poll() {
  try {
    const r = await fetch("/state", {cache: "no-store"});
    if (r.ok) {
      const s = await r.json();
      if (s.run !== undefined) { st = s; at = performance.now(); render(); }
      okAt = Date.now();
    }
  } catch (e) {}
  setTimeout(poll, 250);
}
poll();
requestAnimationFrame(tick);
</script>
</body></html>
""".encode("utf-8")

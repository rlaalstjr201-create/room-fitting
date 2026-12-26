"""host.sh fetches the solver over a network that breaks (check18, 2026-12-26: curl 56, the machine given up before anything was calculated).
Its own curl line, run against a server here: (1) sent on to another address as GitHub does, cut off in the middle
up to 3 times, answering 503 or falling silent, the whole file still arrives;
(2) a file that is not there ends in a failure, and no error page is left in the file's place.
Run: python drape/gpu/test_host.py     FAULT=once|page|stay|wait plants a fault: no second try; an error page taken
for the file; the new address not followed; a silent server waited for"""
import http.server
import os
import pathlib
import random
import re
import shlex
import subprocess
import tempfile
import threading

FAULT = os.environ.get("FAULT", "")
HERE = pathlib.Path(__file__).parent
BODY = random.Random(1).randbytes(300_000)
NAME = "solver.tar.gz"
LONG = 30       # s: a fetch that takes longer waits for a silent server
OVER = threading.Event()


class Shaky(http.server.BaseHTTPRequestHandler):
    """answers with what is left of `trouble`, one for each request, then with the file"""
    trouble = []

    def do_GET(self):
        if self.path == "/" + NAME:
            self.send_response(302)
            self.send_header("Location", "/there/" + NAME)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        what = self.trouble.pop(0) if self.trouble else "well"
        if what in ("gone", "busy"):
            self.send_error(404 if what == "gone" else 503)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        self.wfile.write(BODY if what == "well" else BODY[:random.Random(len(self.trouble)).randrange(len(BODY))])
        if what == "silent":
            OVER.wait(100)
        self.close_connection = True

    def log_message(self, *a):
        pass


def line(port):
    """the curl command of host.sh, asking this server"""
    text = (HERE / "host.sh").read_text(encoding="utf-8")
    found = re.findall(r"curl .*?\.tar\.gz", text)
    assert len(found) == 1, found
    assert "--connect-timeout" in found[0], "an address that never answers is waited for (it cannot be played by a server here)"
    said = re.sub(r"https://.*", f"http://127.0.0.1:{port}/{NAME}", found[0])
    if FAULT == "once":
        said = re.sub(r"--retry\S*( \d+)?", "", said)
    if FAULT == "page":
        said = said.replace("-fsSLO", "-sSLO")
    if FAULT == "stay":
        said = said.replace("-fsSLO", "-fsSO")
    if FAULT == "wait":
        said = re.sub(r"--speed-(time|limit) \d+", "", said)
    for name, quick in (("retry-delay", 1), ("speed-time", 2)):
        said = re.sub(rf"--{name} \d+", f"--{name} {quick}", said)
    return shlex.split(said)


def fetch(port, trouble):
    """(did it say it went well, what lies in the file's place)"""
    Shaky.trouble = list(trouble)
    with tempfile.TemporaryDirectory() as d:
        try:
            done = subprocess.run(line(port), cwd=d, capture_output=True, timeout=60 if "gone" in trouble else LONG)
        except subprocess.TimeoutExpired:
            return False, b""
        file = pathlib.Path(d) / NAME
        return done.returncode == 0, file.read_bytes() if file.exists() else b""


def main():
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Shaky)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    port, bad = server.server_port, []
    for trouble in ([], ["cut"], ["cut", "cut"], ["busy", "cut"], ["cut", "busy", "cut"], ["silent"]):
        well, got = fetch(port, trouble)
        if not well or got != BODY:
            bad.append(f"(1) after {trouble or 'no trouble'}: said {'well' if well else 'failed'}, {len(got)} of {len(BODY)} bytes")
    well, got = fetch(port, ["gone"] * 20)
    if well or got:
        bad.append(f"(2) a file that is not there: said {'well' if well else 'failed'}, {len(got)} bytes left")
    OVER.set()
    server.shutdown()
    print("\n".join(bad) or "host.sh: the solver arrives over a broken network, and a missing one is said to be missing")
    return bool(bad)


if __name__ == "__main__":
    raise SystemExit(main())

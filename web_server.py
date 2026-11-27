"""Resonote web backend (L9 UX) — zero new dependencies.

A tiny HTTP server that exposes the pipeline to a browser:

  GET  /            -> serves the premium front-end (web/index.html)
  GET  /api/demo    -> run the built-in sample melody, return artifacts
  POST /api/arrange -> upload raw file bytes (header X-Filename), run the
                       pipeline, persist artifacts, return JSON with URLs

The client sends the file body verbatim (not multipart) so we don't depend on
the removed ``cgi`` module. Artifacts are written to ``web/results/<id>/`` and
served as static files.

Run:  python web_server.py [--port 8000] [--host 127.0.0.1]
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import uuid
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from pipeline import run, run_import
from importers import is_tab_file
from arrangement import is_llm_configured

_HERE = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(_HERE, "web")
RESULTS_DIR = os.path.join(WEB_DIR, "results")

# alphaTab is already vendored for the independent cross-checker in §5 of the
# README, so the UI renders from that copy instead of a CDN: a desktop shell has
# no business assuming internet access.
ALPHATAB_DIST = os.path.join(_HERE, "tools", "alphatab", "node_modules",
                             "@coderline", "alphatab", "dist")
_VENDOR_PREFIX = "/vendor/alphatab/"

# Windows' mimetype table doesn't know these, and a module served as
# application/octet-stream is refused by the browser as an ES module.
_EXTRA_TYPES = {
    ".mjs": "text/javascript",
    ".js": "text/javascript",
    ".css": "text/css",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".otf": "font/opentype",
    ".json": "application/json",
}

# delete result dirs older than this (avoid disk bloat from uploads)
_MAX_AGE_HOURS = 1


def _params_from(query: str) -> dict:
    qs = parse_qs(query)
    return {
        "style": qs.get("style", ["fingerstyle"])[0],
        "instruction": qs.get("instruction", [""])[0],
        "no_separate": qs.get("no_separate", ["0"])[0].lower() in ("1", "true", "yes"),
        "amt": qs.get("amt", ["auto"])[0],
        "llm": qs.get("llm", ["0"])[0].lower() in ("1", "true", "yes"),
        # which notation the client wants to view first (all four are written)
        "notation": qs.get("notation", ["fingerstyle"])[0],
        "strum": qs.get("strum", ["even"])[0],
        "title": qs.get("title", [""])[0],
    }


def _cleanup_results() -> None:
    if not os.path.isdir(RESULTS_DIR):
        return
    now = time.time()
    for name in os.listdir(RESULTS_DIR):
        p = os.path.join(RESULTS_DIR, name)
        if os.path.isdir(p) and now - os.path.getmtime(p) > _MAX_AGE_HOURS * 3600:
            shutil.rmtree(p, ignore_errors=True)


def arrange_request(body: bytes, filename: str, params: dict) -> dict:
    """Run the pipeline on ``body`` (or the built-in demo) and persist results.

    Pure and testable: no socket involved. Returns a JSON-serializable dict
    with artifact URLs (or ``{"ok": False, "error": ...}`` on failure).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    _cleanup_results()

    rid = uuid.uuid4().hex[:12]
    out_dir = os.path.join(RESULTS_DIR, rid)
    os.makedirs(out_dir, exist_ok=True)

    input_path = None
    is_demo = (filename == "__demo__")
    if not is_demo:
        ext = os.path.splitext(filename)[1] or ".bin"
        tmp = tempfile.NamedTemporaryFile(
            suffix=ext, delete=False, prefix="resonote_in_")
        try:
            tmp.write(body)
        finally:
            tmp.close()
        input_path = tmp.name

    try:
        instruction = params.get("instruction", "")
        use_llm = bool(params.get("llm", False)) or (
            bool(instruction) and is_llm_configured())
        if params.get("llm", False) and not is_llm_configured():
            return {"ok": False,
                    "error": "LLM requested but RESONOTE_LLM_API_KEY is not set."}
        # A tab somebody already made is ground truth: importing keeps their
        # string/fret choices and only re-typesets. That is a different job
        # from arranging, and it is the difference between "give me my own PDF
        # of this tab" and "invent me a tab for this recording" -- so the file
        # extension decides, exactly as it does on the command line.
        if input_path and is_tab_file(filename):
            res = run_import(
                input_path,
                gp5_path=os.path.join(out_dir, "out.gp5"),
                midi_path=os.path.join(out_dir, "out.mid"),
                wav_path=os.path.join(out_dir, "out.wav"),
                html_path=os.path.join(out_dir, "preview.html"),
            )
            mode = "import"
        else:
            res = run(
                input_path,
                demo=is_demo,
                no_separate=params.get("no_separate", False),
                amt=params.get("amt", "auto"),
                style=params.get("style", "fingerstyle"),
                instruction=instruction,
                llm=use_llm,
                gp5_path=os.path.join(out_dir, "out.gp5"),
                midi_path=os.path.join(out_dir, "out.mid"),
                wav_path=os.path.join(out_dir, "out.wav"),
                html_path=os.path.join(out_dir, "preview.html"),
            )
            mode = "arrange"
    except Exception as exc:  # surface a usable message to the UI
        return {"ok": False, "error": str(exc)}
    finally:
        if input_path:
            try:
                os.unlink(input_path)
            except OSError:
                pass

    # All four notations are views of the SAME arrangement (res.placed +
    # res.analysis), never a second transcription. Generating them here means
    # a browser can offer piano / jianpu / chordsheet downloads from one upload.
    # Failures are non-fatal: the classic GP5/MIDI/WAV artifacts still return.
    notation_urls = {}
    try:
        import scores
        specs = {
            "piano": ("out.piano.musicxml", ".musicxml"),
            "jianpu": ("out.jianpu.html", ".html"),
            "chordsheet": ("out.chordsheet.html", ".html"),
        }
        for name, (fname, _suffix) in specs.items():
            kw = {}
            if name == "chordsheet":
                kw["strum_pattern"] = params.get("strum", "even")
            path = scores.write(name, res.placed, os.path.join(out_dir, fname),
                                tempo=float(res.tempo or 120.0),
                                title=params.get("title") or "Resonote",
                                analysis=getattr(res, "analysis", None), **kw)
            notation_urls[f"{name}_url"] = f"/results/{rid}/{os.path.basename(path)}"
    except Exception as exc:  # keep the core artifacts usable
        notation_urls["notation_error"] = str(exc)

    return {
        "ok": True,
        "mode": mode,          # "arrange" (we invented it) vs "import" (we kept it)
        "ascii_tab": res.ascii_tab,
        # Notes as beats, for the in-page SVG preview. Sending them means the
        # browser draws the tab instead of showing a <pre> of ASCII art --
        # which is what a GUI is for. Capped by the client, not here, so a
        # caller can render as much as it wants.
        "notes": [
            {"string": p.string, "fret": p.fret, "finger": p.finger,
             "onset": round(p.onset * float(res.tempo or 120.0) / 60.0, 3),
             "duration": round(p.duration * float(res.tempo or 120.0) / 60.0, 3),
             "role": p.role or ""}
            for p in res.placed
        ],
        "summary": res.summary,
        "tempo": res.tempo,
        "key": res.key,
        "role_counts": res.role_counts,
        "note_count": len(res.placed),
        "judge_backend": "llm" if use_llm else "rules",
        "notation": params.get("notation", "fingerstyle"),
        "gp5_url": f"/results/{rid}/out.gp5",
        "midi_url": f"/results/{rid}/out.mid",
        "wav_url": f"/results/{rid}/out.wav",
        "html_url": f"/results/{rid}/preview.html",
        **notation_urls,
    }


class Handler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, **_EXTRA_TYPES}

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=WEB_DIR, **kwargs)

    def translate_path(self, path: str) -> str:
        """/vendor/alphatab/* comes from the vendored dist, not from web/.

        Every ``.``/``..`` component is dropped, so a crafted URL cannot climb
        out of that directory into the rest of the machine.
        """
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith(_VENDOR_PREFIX):
            tail = clean[len(_VENDOR_PREFIX):].replace("\\", "/")
            parts = [p for p in tail.split("/") if p and p not in (".", "..")]
            return os.path.join(ALPHATAB_DIST, *parts) if parts else ALPHATAB_DIST
        return super().translate_path(path)

    def _send_json(self, obj: dict, status: int = 200) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith("/api/"):
            self._handle_api_get()
            return
        super().do_GET()

    def do_POST(self):
        if self.path.startswith("/api/arrange"):
            self._handle_api_post()
            return
        self.send_error(405)

    def do_OPTIONS(self):
        """CORS preflight for the cross-origin upload workbench.

        The static showcase (different host) sends X-Filename with POST, which
        makes the browser send OPTIONS first. Without this the whole
        static-site + API-server deployment fails before any request lands.
        """
        if self.path.startswith("/api/"):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "X-Filename, Content-Type")
            self.send_header("Access-Control-Max-Age", "86400")
            self.send_header("Content-Length", "0")
            self.end_headers()
        else:
            self.send_error(405)

    def _handle_api_get(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/demo":
            payload = arrange_request(b"", "__demo__", _params_from(parsed.query))
            self._send_json(payload, 200 if payload.get("ok") else 500)
        else:
            self.send_error(404)

    def _handle_api_post(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0) or 0)
        body = self.rfile.read(length) if length else b""
        filename = self.headers.get("X-Filename", "input.bin")
        payload = arrange_request(body, filename, _params_from(parsed.query))
        self._send_json(payload, 200 if payload.get("ok") else 500)

    def log_message(self, fmt, *args):  # quieter console
        return


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    os.makedirs(WEB_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    httpd = ThreadingHTTPServer((host, port), Handler)
    url = f"http://{host}:{port}"
    print(f"Resonote web running at {url}")
    print("Press Ctrl+C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping.")
        httpd.shutdown()


def main():
    import argparse
    from arrangement import load_env_file
    load_env_file()          # .env -> os.environ, so the LLM layer can engage

    ap = argparse.ArgumentParser(description="Resonote web server")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    serve(args.host, args.port)


if __name__ == "__main__":
    main()

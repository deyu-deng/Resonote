"""Say what the pipeline is doing while it does it.

The problem this solves is not cosmetic. Transcription of a four-minute song
runs at 2.35x realtime on CPU, so the command sits silent for ten minutes --
long enough that a user reasonably assumes it has hung, kills it, and loses the
work. A stage name and a running clock is the whole fix.

Two output modes, because a pipe is not a terminal:

* **terminal** -- one line, rewritten in place, ``transcribing 1:42``. The
  clock is the point: a number that moves is the difference between "working"
  and "stuck".
* **piped** -- one plain line per stage, no carriage returns, no clock. A log
  file should contain events, not a thousand frames of the same sentence.

Nothing here is required for correctness; a caller that passes no ``progress``
gets exactly the old behaviour.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Optional, TextIO

# How often the in-place clock is redrawn. Fast enough to look alive, slow
# enough not to spend measurable time formatting strings.
TICK = 0.5


def _clock(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


class StageProgress:
    """Callable handed to the pipeline as ``progress=``.

    Usage::

        prog = StageProgress()
        res = run(path, progress=prog)
        prog.done()

    Calling it starts a stage; the previous one is closed with its duration.
    """

    def __init__(self, stream: Optional[TextIO] = None, enabled: bool = True):
        self.stream = stream or sys.stdout
        self.enabled = enabled
        self._tty = bool(getattr(self.stream, "isatty", lambda: False)())
        self._stage: Optional[str] = None
        self._t0 = 0.0
        self._started = 0.0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.stages: list = []          # [(stage, seconds)] once closed

    # -- internals ------------------------------------------------------
    def _write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except Exception:
            pass                        # a closed pipe must not kill the run

    def _tick(self) -> None:
        while not self._stop.wait(TICK):
            if self._stage is None:
                continue
            self._write(f"\r  {self._stage} {_clock(time.time() - self._t0)}  ")

    def _close_stage(self) -> None:
        if self._stage is None:
            return
        took = time.time() - self._t0
        self.stages.append((self._stage, took))
        if self._tty:
            # overwrite the clock with the final duration, then leave the line
            self._write(f"\r  {self._stage} {_clock(took)}  ✓\n")
        else:
            self._write(f"  {self._stage}: {took:.1f}s\n")
        self._stage = None

    # -- public ---------------------------------------------------------
    def __call__(self, stage: str) -> None:
        if not self.enabled:
            return
        if self._started == 0.0:
            self._started = time.time()
        self._close_stage()
        self._stage = stage
        self._t0 = time.time()
        if self._tty:
            if self._thread is None:
                self._thread = threading.Thread(target=self._tick, daemon=True)
                self._thread.start()
            self._write(f"\r  {stage} 0:00  ")
        else:
            self._write(f"  {stage}…\n")

    def done(self) -> None:
        if not self.enabled:
            return
        self._close_stage()
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self._tty and self._started:
            self._write(f"  done in {_clock(time.time() - self._started)}\n")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.done()
        return False

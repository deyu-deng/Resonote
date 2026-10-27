"""M23 — stage progress for a command that would otherwise sit silent.

The failure this prevents is not cosmetic: a four-minute song transcribes for
ten minutes on CPU, and a command that prints nothing for ten minutes gets
killed by its user. What is asserted here is the shape of the output in both
modes, because a pipe is not a terminal and a log file should not contain a
thousand frames of the same sentence.
"""

import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from progress import StageProgress, _clock


class FakeTTY(io.StringIO):
    def isatty(self):
        return True


class FakePipe(io.StringIO):
    def isatty(self):
        return False


def test_clock_formats_minutes_and_seconds():
    assert _clock(0) == "0:00"
    assert _clock(7) == "0:07"
    assert _clock(62) == "1:02"
    assert _clock(600) == "10:00"


def test_a_pipe_gets_one_line_per_stage_and_no_carriage_returns():
    out = FakePipe()
    p = StageProgress(stream=out)
    p("transcribing")
    p("arranging")
    p.done()
    text = out.getvalue()
    assert "\r" not in text, "a log file must not fill with redraws"
    assert "transcribing…" in text
    assert "arranging…" in text
    assert "transcribing:" in text, "each stage closes with its duration"


def test_a_terminal_redraws_in_place_and_closes_with_a_tick():
    out = FakeTTY()
    p = StageProgress(stream=out)
    p("transcribing")
    p.done()
    text = out.getvalue()
    assert "\r" in text, "a terminal should rewrite the same line"
    assert "✓" in text
    assert "done in" in text


def test_the_previous_stage_is_closed_when_the_next_begins():
    out = FakePipe()
    p = StageProgress(stream=out)
    p("transcribing")
    p("arranging")
    assert len(p.stages) == 1
    assert p.stages[0][0] == "transcribing"
    assert p.stages[0][1] >= 0.0


def test_done_is_idempotent():
    out = FakePipe()
    p = StageProgress(stream=out)
    p("writing")
    p.done()
    p.done()                      # a second call must not raise or duplicate
    assert out.getvalue().count("writing:") == 1


def test_disabled_progress_writes_nothing():
    out = FakePipe()
    p = StageProgress(stream=out, enabled=False)
    p("transcribing")
    p.done()
    assert out.getvalue() == ""


def test_a_closed_stream_does_not_kill_the_run():
    """Printing progress must never be the reason a long job fails."""
    class Broken:
        def write(self, _):
            raise OSError("pipe closed")

        def flush(self):
            raise OSError("pipe closed")

        def isatty(self):
            return False

    p = StageProgress(stream=Broken())
    p("transcribing")             # must not raise
    p.done()

"""Exercise delayed search callbacks independently of UCI scheduling."""

from dataclasses import replace
from types import SimpleNamespace

import chess
import pytest

from chess_overlay.config import AppConfig
from chess_overlay.models import AnalysisResult, EngineLine
from chess_overlay.pipeline.controller import PipelineController


@pytest.fixture
def pipeline(qapp):
    requests, emitted = [], []
    engine = SimpleNamespace(analyze_async=lambda fen, white, cb, **kwargs: requests.append(cb))
    ctl = PipelineController(AppConfig(), None, None, None, engine)
    ctl.analysis_updated.connect(emitted.append)
    ctl._mode = "WATCHING_LOCKED"
    return ctl, requests, emitted


START = AnalysisResult(chess.STARTING_FEN, "w", True,
                       (EngineLine(1, ("e2e4",), ("e4",), 20, None, 10),), is_final=True)


def test_cached_analysis_deferred_until_clean_scan_commit(pipeline):
    ctl, requests, emitted = pipeline
    ctl._trigger_engine_for_state(START)
    requests[0](START)
    ctl._mode = "SCANNING_CLEAN"
    ctl._trigger_engine_for_state(START)
    assert len(requests) == len(emitted) == 1
    ctl._mode = "WATCHING_LOCKED"
    ctl._trigger_engine_for_state(START)
    assert len(requests) == 1 and emitted == [START, START]


def test_flip_retry_and_alternatives_do_not_reuse_wrong_results(pipeline):
    ctl, requests, emitted = pipeline
    ctl._trigger_engine_for_state(START)
    requests[0](replace(START, lines=(), error="temporary engine failure"))
    ctl._trigger_engine_for_state(START)
    requests[1](START)
    flipped = replace(START, white_at_bottom=False)
    ctl._trigger_engine_for_state(flipped)
    requests[2](flipped)
    ctl._trigger_engine_for_state(flipped, widen=True)
    requests[3](replace(flipped, depth=14))
    ctl._trigger_engine_for_state(flipped)
    assert len(requests) == 4 and emitted[-1] == flipped


def test_superseded_callbacks_cannot_replace_final_or_cache(pipeline):
    ctl, requests, emitted = pipeline
    for _ in range(1000):
        ctl._trigger_engine_for_state(START, force=True)
    requests[-1](START)
    for cb in reversed(requests[:-1]):
        cb(replace(START, depth=1))
    ctl._trigger_engine_for_state(START)
    assert emitted == [START, START]

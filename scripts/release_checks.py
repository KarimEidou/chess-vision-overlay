"""Run with python -m scripts.release_checks reports/name (development dependencies)."""
import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtCore import Qt
from dataclasses import replace
from pathlib import Path
from statistics import median
from unittest.mock import patch
from chess_overlay.vision.state_tracker import _find_1ply_transition, _find_2ply_transition
import sys
import tempfile
import time
import chess
import numpy as np
from PySide6.QtWidgets import QApplication
from chess_overlay import __version__
from chess_overlay.ui.main_window import MainWindow
from chess_overlay.models import AnalysisResult, BoardRect, BoardDetection, EngineLine, PipelineTelemetry
from chess_overlay.vision.state_tracker import StateTracker
from tests.test_pipeline_and_ui import (_MockCapturer, AppConfig, BoardDetector, PipelineController,
                                       PieceClassifier, StockfishEngine, MODEL_PATH, render_board_bgr)


def sample(name, fn, count):
    durations = []
    fn()
    for _ in range(count):
        t = time.perf_counter()
        fn()
        durations.append((time.perf_counter()-t)*1000)
    print(name, "median/p95 ms", round(median(durations),4), round(np.percentile(durations,95),4))


def run(prefix):
    Path(prefix).parent.mkdir(parents=True, exist_ok=True)
    print("Version",__version__)
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig()
    cfg.ui.compact_mode = False
    cfg.engine.stockfish_path = str(Path("assets/engine/stockfish.exe").resolve())
    model = PieceClassifier(MODEL_PATH)
    board = chess.Board()
    for san in ("e4", "e5"):
        board.push_san(san)
    frame = render_board_bgr(board.fen(), board_px=816, highlights=[(1,4),(3,4)])
    detector = BoardDetector()
    cap = _MockCapturer(frame)
    engine = StockfishEngine(cfg.engine)
    ctl = PipelineController(cfg, cap, detector, model, engine)
    with tempfile.TemporaryDirectory() as temp:
        w = MainWindow(cfg,cap,ctl,engine,config_path=Path(temp)/"cfg.json",enable_system_integrations=False)
        for view in (w, w.overlay):
            view.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
        w.show()
        app.processEvents()
        w._auto_registered = True
        w.grab().save(prefix+"-idle.png")
        det = BoardDetection(BoardRect(390,40,510,510), .99, (238,238,210),(118,150,86))
        state = StateTracker(stability_frames=1).update(model.classify_board(frame),[(1,4),(3,4)])
        w._on_board_detected(det)
        w._on_state_updated(state,det)
        line = EngineLine(1,("g1f3","b8c6","f1b5","a7a6"),("Nf3","Nc6","Bb5","a6"),38,None,16,nps=2800000)
        analysis = AnalysisResult(state.fen,"w",True,(line,),depth=16,elapsed_ms=140,is_final=True)
        w._on_analysis_updated(analysis)
        w._on_telemetry_updated(PipelineTelemetry(status="Locked • Ready", fps=60, recognition_confidence=.968))
        for i in (0,1,2,0):
            w._tab_buttons[i].click()
            app.processEvents()
            w.grab().save(prefix+f"-{i}.png")
        w._apply_compact_mode(True,save=False)
        app.processEvents()
        w.grab().save(prefix+"-compact.png")
        w._apply_compact_mode(False,save=False)
        app.processEvents()
        def render():
            w.grab()
        def update():
            w._on_analysis_updated(analysis)
            app.processEvents()
        counter=iter(range(500))
        def change():
            n=next(counter)
            w._on_analysis_updated(replace(analysis,lines=(replace(line,score_cp=n%101),)))
            app.processEvents()
        sample("HUD redraw",render,90)
        sample("HUD repeated analysis",update,120)
        sample("HUD changing scores",change,120)
        sample("816px full repeat",lambda:model.classify_board(frame),60)
        different=frame.copy()
        def varying():
            different[10:13,20:32]=next(counter)%254
            model.classify_board(different)
        sample("816px changing pixels",varying,60)
        sample("816px board verify",lambda:detector.verify_locked_board(frame,BoardRect(0,0,816,816)),30)
        # Simulate a late engine callback after the next state was committed.
        b = board.copy()
        b.push_uci("g1f3")
        next_state = replace(state, fen=b.fen(),turn="b")
        w._on_state_updated(next_state,det)
        w._on_analysis_updated(analysis)
        stale = w._hero_move_lbl.text() == "Nf3"
        print("Stale move displayed", stale)
        assert not stale
        sample("one ply", lambda: _find_1ply_transition(board,b.board_fen()),100)
        b.push_uci("b8c6")
        sample("two ply", lambda: _find_2ply_transition(board,b.board_fen()),50)

        # Sample the real evaluation animation on a deterministic 16ms clock.
        overlay = w.overlay
        overlay._anim_timer.stop()
        overlay._display_white_ratio = overlay._target_white_ratio = .5
        boosted = replace(analysis,lines=(replace(line,score_cp=700),))
        with patch("time.perf_counter") as clock:
            clock.return_value = 1.0
            overlay.set_analysis(boosted)
            samples = [overlay._display_white_ratio]
            for frame_no in range(1,41):
                clock.return_value = 1.0 + frame_no*.016
                overlay._step_eval_anim()
                samples.append(overlay._display_white_ratio)
                if not overlay._anim_timer.isActive():
                    break
            jump = np.max(np.abs(np.diff(samples))) / abs(.5-overlay._target_white_ratio)
            print("Evaluation peak step", round(float(jump),4), "settle ms",frame_no*16)
        assert samples[-1] == overlay._target_white_ratio
        assert all(x <= y for x,y in zip(samples,samples[1:]))
        w.close()
        engine.close()


if __name__=="__main__":
    run(sys.argv[1])

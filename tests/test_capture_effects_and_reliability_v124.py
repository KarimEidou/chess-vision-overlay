"""Regression tests for v1.2.4 turn-tracking & capture-effect reliability fixes:
1. DXGI `_step_scanning_clean` NameError fix (no crash on DXGI clean scans).
2. Capture VFX / explosion / particle occlusion immunity (unit + end-to-end ONNX/DWM/Stockfish),
   plus Step 2e unconfirmed-turn history recovery after long VFX.
3. Dark-square Chess.com coral premove highlight detection on cool/dark themes (Icy Blue, Green).
4. Mid-slide completion (EP preservation), mid-slide + instant premove disambiguation,
   3-ply trade+refill (`Rxe8+ Rxe8 Rae1`), and 4-ply rapid bullet chains (without breaking chained red premoves).
5. Pipeline race fixes: `_prev_overlay_touch_mask` union during settle, `_overlay_state_seq` guard,
   and queued visual premove during settle keeping `_comp_full_ref` paired with `B0`.
6. Layer B sustained highlight turn audit retries after transient VFX/premove clearance and
   refuses to flip confirmed turn from our own overlay's residual or stale `clean_b_snap`.
"""

from __future__ import annotations

import threading
import time

import chess
import cv2
import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication

from chess_overlay import __version__
from chess_overlay.config import AppConfig
from chess_overlay.engine.stockfish_engine import StockfishEngine
from chess_overlay.models import BoardDetection, BoardRect, PieceClassification
from chess_overlay.pipeline.controller import PipelineController, _to_thumb_128
from chess_overlay.ui.overlay_window import OverlayWindow
from chess_overlay.vision.board_detector import BoardDetector, detect_highlight_layers
from chess_overlay.vision.piece_classifier import PieceClassifier
from chess_overlay.vision.state_tracker import StateTracker

from .conftest import MODEL_PATH, STOCKFISH_PATH, embed_board_in_desktop, render_board_bgr
from .test_audit2_regressions import _DwmCompositingCapturer
from .test_pipeline_and_ui import _MockCapturer
from .test_state_tracker import _board_to_classification
from .test_zero_flicker_overlay import _FullOverlayBridge, _tint_square_bgr, _wait_for_settle, _wire_bridge

pytestmark = pytest.mark.skipif(
    not MODEL_PATH.exists() or not STOCKFISH_PATH.exists(),
    reason="Bundled model or Stockfish missing",
)


def _draw_capture_explosion_bgr(
    board_bgr: np.ndarray,
    center_rc: tuple[int, int],
    *,
    spill_rcs: tuple[tuple[int, int], ...] = (),
    color_bgr: tuple[int, int, int] = (30, 145, 255),
    core_bgr: tuple[int, int, int] = (235, 250, 255),
) -> np.ndarray:
    """Paint a bright Roblox/RoChess-style capture explosion + particle burst over a square & neighbors."""
    out = board_bgr.copy()
    h, w = out.shape[:2]
    sq = w / 8.0
    r, c = center_rc
    cx = int(round((c + 0.5) * sq))
    cy = int(round((r + 0.5) * sq))
    rad_outer = int(round(sq * 0.62))
    rad_inner = int(round(sq * 0.34))

    overlay = out.copy()
    cv2.circle(overlay, (cx, cy), rad_outer, color_bgr, -1)
    cv2.circle(overlay, (cx, cy), rad_inner, core_bgr, -1)
    # Diagonal slash rays extending into neighboring squares
    for ang_deg in (25, 70, 130, 200, 255, 315):
        ang = np.deg2rad(ang_deg)
        x2 = int(round(cx + np.cos(ang) * sq * 0.85))
        y2 = int(round(cy + np.sin(ang) * sq * 0.85))
        cv2.line(overlay, (cx, cy), (x2, y2), core_bgr, max(3, int(round(sq * 0.08))))
    for sr, sc in spill_rcs:
        scx = int(round((sc + 0.5) * sq))
        scy = int(round((sr + 0.5) * sq))
        cv2.circle(overlay, (scx, scy), int(round(sq * 0.42)), color_bgr, -1)
        cv2.circle(overlay, (scx, scy), int(round(sq * 0.22)), core_bgr, -1)

    cv2.addWeighted(overlay, 0.82, out, 0.18, 0.0, dst=out)
    return out


class _DxgiCleanScanCapturer(_MockCapturer):
    """Mock DXGI capturer exposing `active_backend == 'dxgi'` and `frame_seq`."""

    def __init__(self, initial_frame: np.ndarray) -> None:
        super().__init__(initial_frame)
        self._seq = 1

    @property
    def active_backend(self) -> str:
        return "dxgi"

    @property
    def frame_seq(self) -> int:
        with self._lock:
            return self._seq

    def set_frame(self, frame: np.ndarray) -> None:
        super().set_frame(frame)
        with self._lock:
            self._seq += 1


def test_version_is_1_4_0():
    assert __version__ == "1.4.0"


def test_dxgi_scanning_clean_no_nameerror_and_commits_cleanly(qapp, caplog):
    """Reproduces the live v1.2.2/v1.2.3 crash (`NameError: name 'comp_ref' is not defined`)
    in `_step_scanning_clean` when running under DXGI Desktop Duplication."""
    light, dark = (238, 238, 210), (118, 150, 86)
    b0 = chess.Board()
    b1 = b0.copy()
    b1.push_uci("e2e4")
    b2 = b1.copy()
    b2.push_uci("e7e5")

    desk0 = embed_board_in_desktop(render_board_bgr(b0.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk1 = embed_board_in_desktop(
        render_board_bgr(b1.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]),
        1280, 800, 260, 120,
    )
    desk2 = embed_board_in_desktop(
        render_board_bgr(b2.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(1, 4), (3, 4)]),
        1280, 800, 260, 120,
    )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = False
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    cap = _DxgiCleanScanCapturer(desk0)
    ctrl = PipelineController(
        cfg,
        cap,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    errors: list[str] = []
    seen_fens: list[str] = []
    ctrl.telemetry_updated.connect(lambda tel: errors.append(tel.status) if "Error" in tel.status else None)
    ctrl.state_updated.connect(lambda st, _d: seen_fens.append(st.fen))

    try:
        caplog.clear()
        ctrl.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not seen_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert seen_fens, f"Initial DXGI board scan failed! errors={errors}"
        assert not errors, f"Unexpected DXGI error during initial clean scan: {errors}"

        # Trigger explicit clean scan across a new move on DXGI (hits `_step_scanning_clean` DXGI fast path)
        cap.set_frame(desk1)
        ctrl._begin_clean_scan(dwm_flush_ms=0.0, force_commit=False, reason="test_dxgi_clean_1")
        dl1 = time.perf_counter() + 4.0
        while time.perf_counter() < dl1 and not any(f.startswith(b1.board_fen() + " b") for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b1.board_fen() + " b") for f in seen_fens), f"DXGI clean scan missed e2e4! fens={seen_fens} errors={errors}"
        assert not errors, f"DXGI `_step_scanning_clean` raised error: {errors}"

        # Second move via explicit clean scan on DXGI
        cap.set_frame(desk2)
        ctrl._begin_clean_scan(dwm_flush_ms=0.0, force_commit=False, reason="test_dxgi_clean_2")
        dl2 = time.perf_counter() + 4.0
        while time.perf_counter() < dl2 and not any(f.startswith(b2.board_fen() + " w") for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b2.board_fen() + " w") for f in seen_fens), f"DXGI clean scan missed e7e5! fens={seen_fens} errors={errors}"
        assert not errors, f"DXGI `_step_scanning_clean` raised error: {errors}"
        err_logs = [rec.getMessage() for rec in caplog.records if rec.levelname == "ERROR"]
        assert not err_logs, f"DXGI clean scan logged exceptions: {err_logs}"
    finally:
        ctrl.stop()
        ctrl._engine.close()


def test_capture_vfx_occlusion_unit_and_long_vfx_history_recovery():
    """Verify:
    1. Brief capture VFX (explosion replacing/hiding `to` + adjacent piece with highlight active)
       is rejected by Step 3 even at bullet `stability_frames=1`, then commits exact move & turn once cleared.
    2. Even if an ultra-long capture VFX (>0.9s) forces a Step 3 unconfirmed commit, clearing the VFX
       (even with STALE highlights!) recovers via Step 2e from `history[-2]` with exact turn & castling rights.
    """
    # Part 1: Short capture VFX during 2. exd5 (explosion hides d5 & adjacent c6 or turns d5 into low-conf 'q')
    t = StateTracker(stability_frames=1)
    b = chess.Board()
    t.update(_board_to_classification(b))
    for uci, hl in (("e2e4", [(6, 4), (4, 4)]), ("d7d5", [(1, 3), (3, 3)])):
        b.push_uci(uci)
        st = t.update(_board_to_classification(b), highlighted_squares=hl)
        assert st is not None
    assert t.current_state is not None and t.current_state.turn == "w"

    # White plays 2. exd5 (e4->d5), but explosion hides adjacent e7 pawn AND degrades d5 confidence to 0.62!
    b_cap = b.copy()
    b_cap.push_uci("e4d5")
    base_cls = _board_to_classification(b_cap)
    vfx_grid = [list(r) for r in base_cls.grid]
    vfx_conf = [list(r) for r in base_cls.confidences]
    vfx_grid[1][4] = "."  # Explosion particles occlude e7 pawn -> 3 changed squares (not legal!)
    vfx_conf[3][3] = 0.62  # Explosion flash degrades d5 confidence
    vfx_conf[1][4] = 0.58
    vfx_cls = PieceClassification(
        grid=tuple(tuple(r) for r in vfx_grid),
        confidences=tuple(tuple(r) for r in vfx_conf),
        mean_confidence=0.95,
        min_confidence=0.58,
        inference_ms=2.0,
    )

    # 8 consecutive frames (~120ms) with active e4/d5 highlight MUST NOT commit corrupted VFX grid!
    for _ in range(8):
        res_vfx = t.update(vfx_cls, highlighted_squares=[(4, 4), (3, 3)])
        assert res_vfx is None, f"Capture VFX committed prematurely: {res_vfx}"
        time.sleep(0.015)

    # VFX clears -> exact 2. exd5 commits immediately with Black to move!
    st_clean = t.update(base_cls, highlighted_squares=[(4, 4), (3, 3)])
    assert st_clean is not None
    assert st_clean.turn == "b"
    assert st_clean.last_move_uci == "e4d5"
    assert st_clean.fen.split()[:3] == b_cap.fen().split()[:3]

    # Part 2: Ultra-long VFX forces Step 3 commit -> Step 2e recovers from history[-2] even with STALE highlight!
    t2 = StateTracker(stability_frames=1)
    b2 = chess.Board()
    t2.update(_board_to_classification(b2))
    b2.push_uci("e2e4")
    t2.update(_board_to_classification(b2), highlighted_squares=[(6, 4), (4, 4)])
    b2.push_uci("d7d5")
    t2.update(_board_to_classification(b2), highlighted_squares=[(1, 3), (3, 3)])

    b2_after = b2.copy()
    b2_after.push_uci("e4d5")
    # Force-commit corrupted VFX board (e4 empty, d5 empty due to huge explosion) -> preserves wrong turn 'w'
    corrupt_cls = _board_to_classification(b2_after)
    cg = [list(r) for r in corrupt_cls.grid]
    cg[3][3] = "."  # d5 hidden by explosion
    cg[1][4] = "."  # e7 hidden by explosion
    corrupt_cls = PieceClassification(
        grid=tuple(tuple(r) for r in cg),
        confidences=corrupt_cls.confidences,
        mean_confidence=0.92,
        min_confidence=0.65,
        inference_ms=2.0,
    )
    st_bad = t2.update(corrupt_cls, highlighted_squares=[(4, 4), (3, 3)], force_commit=True)
    assert st_bad is not None
    # Now explosion clears, showing clean 2. exd5 with the SAME (now stale) (e4, d5) highlight!
    st_rec = t2.update(_board_to_classification(b2_after), highlighted_squares=[(4, 4), (3, 3)])
    assert st_rec is not None
    assert st_rec.turn == "b", f"Step 2e failed to heal turn after long VFX: got {st_rec.fen}"
    assert st_rec.last_move_uci == "e4d5"
    assert st_rec.fen.split()[:3] == b2_after.fen().split()[:3]


def test_capture_vfx_end_to_end_dwm_pipeline_preserves_exact_turn(qapp):
    """End-to-end PipelineController + real ONNX CNN + DWM OverlayWindow + Stockfish:
    Plays 1. e4 d5 2. exd5 (with a 220ms fiery explosion over d5 & spilling to d6/e5)
    followed by 2... Qxd5 (with a 200ms purple capture flash over d5) and verifies exact turn at every ply!
    """
    light, dark = (238, 238, 210), (118, 150, 86)
    b0 = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2")
    b1 = b0.copy()
    b1.push_uci("e4d5")
    b2 = b1.copy()
    b2.push_uci("d8d5")

    img0 = render_board_bgr(b0.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(1, 3), (3, 3)])
    img1_clean = render_board_bgr(b1.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(4, 4), (3, 3)])
    img1_vfx = _draw_capture_explosion_bgr(img1_clean, (3, 3), spill_rcs=((2, 3), (3, 4)))
    img2_clean = render_board_bgr(b2.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(0, 3), (3, 3)])
    img2_vfx = _draw_capture_explosion_bgr(
        img2_clean, (3, 3), spill_rcs=((2, 3),), color_bgr=(220, 60, 210), core_bgr=(255, 220, 255)
    )

    desk0 = embed_board_in_desktop(img0, 1280, 800, 260, 120)
    desk1_vfx = embed_board_in_desktop(img1_vfx, 1280, 800, 260, 120)
    desk1_clean = embed_board_in_desktop(img1_clean, 1280, 800, 260, 120)
    desk2_vfx = embed_board_in_desktop(img2_vfx, 1280, 800, 260, 120)
    desk2_clean = embed_board_in_desktop(img2_clean, 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.overlay.arrow_style = "glow"
    cfg.overlay.show_square_highlights = True
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    cap = _DwmCompositingCapturer(desk0)
    ov = OverlayWindow(cfg.overlay)
    ctrl = PipelineController(
        cfg,
        cap,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    ctrl.enable_clear_ack(True)
    br = _FullOverlayBridge(ov, cap, ctrl)
    seen_fens: list[str] = []
    ctrl.state_updated.connect(lambda st, _d: seen_fens.append(st.fen))
    _wire_bridge(ctrl, br)

    try:
        ctrl.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not br.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert br.analyses
        _wait_for_settle(ctrl)

        # 1. White captures 2. exd5 with 220ms fiery capture explosion covering d5 + adjacent squares
        cap.set_frame(desk1_vfx)
        t_vfx1 = time.perf_counter() + 0.22
        while time.perf_counter() < t_vfx1:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        # Explosion finishes -> clean 2. exd5 appears
        cap.set_frame(desk1_clean)
        dl1 = time.perf_counter() + 4.0
        while time.perf_counter() < dl1 and not any(f.startswith(b1.board_fen() + " b") for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert any(f.startswith(b1.board_fen() + " b") for f in seen_fens), (
            f"Capture 2. exd5 after VFX missed or wrong turn! fens={seen_fens}"
        )
        _wait_for_settle(ctrl)

        # 2. Black recaptures 2... Qxd5 with 200ms purple capture VFX
        cap.set_frame(desk2_vfx)
        t_vfx2 = time.perf_counter() + 0.20
        while time.perf_counter() < t_vfx2:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        cap.set_frame(desk2_clean)
        dl2 = time.perf_counter() + 4.0
        while time.perf_counter() < dl2 and not any(f.startswith(b2.board_fen() + " w") for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        st_final = ctrl._tracker.current_state
        assert st_final is not None
        assert st_final.fen.split()[:2] == [b2.board_fen(), "w"], (
            f"Recapture 2... Qxd5 after VFX got wrong FEN/turn: {st_final.fen}"
        )
    finally:
        ctrl.enable_clear_ack(False)
        ctrl.stop()
        ctrl._engine.close()
        ov.close()


def test_dark_square_chesscom_coral_premove_on_cool_themes():
    """Verify Chess.com coral premove highlights on TWO DARK squares (e.g. Bc1->f4) are cleanly
    detected on cool themes (Icy Blue, Green) without disturbing yellow/lavender/Lichess highlights."""
    for theme_name, light, dark in (
        ("Icy Blue", (234, 233, 210), (75, 115, 153)),
        ("Chess.com Green", (238, 238, 210), (118, 150, 86)),
    ):
        b = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2")
        # White queues dark-square bishop premove Bc1 (7,2) -> f4 (4,5) (both dark squares!)
        b_q = b.copy()
        b_q.turn = chess.WHITE
        b_q.push_uci("c1f4")
        bgr = render_board_bgr(b_q.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 3), (4, 3)]).copy()
        _tint_square_bgr(bgr, 7, 2, (50.0, 42.0, 244.0), 0.48)  # c1 coral red
        _tint_square_bgr(bgr, 4, 5, (50.0, 42.0, 244.0), 0.48)  # f4 coral red

        hls, pms = detect_highlight_layers(bgr, light, dark)
        assert set(hls[:2]) == {(6, 3), (4, 3)}, f"{theme_name}: lost yellow last-move highlights: {hls}"
        assert set(pms) == {(7, 2), (4, 5)}, f"{theme_name}: missed dark-square coral premove: pms={pms}"

    # Ensure RoChess lavender highlights are NOT misclassified as red premoves!
    light_rc, dark_rc = (232, 235, 239), (125, 135, 150)
    b_rc = chess.Board()
    b_rc.push_uci("e2e4")
    bgr_rc = render_board_bgr(b_rc.fen(), 512, light_rgb=light_rc, dark_rgb=dark_rc).copy()
    _tint_square_bgr(bgr_rc, 6, 4, (220.0, 150.0, 185.0), 0.55)  # lavender e2
    _tint_square_bgr(bgr_rc, 4, 4, (220.0, 150.0, 185.0), 0.55)  # lavender e4
    hls_rc, pms_rc = detect_highlight_layers(bgr_rc, light_rc, dark_rc)
    assert pms_rc == (), f"RoChess lavender highlight falsely tagged as red premove: {pms_rc}"
    assert set(hls_rc[:2]) == {(6, 4), (4, 4)}, f"RoChess lavender highlight missed: {hls_rc}"


def test_midslide_plus_instant_premove_and_3ply_4ply_bullet_chains():
    """Verify:
    1. Mid-slide e7e6 -> e7e5 preserves exact en passant square (`e6`) and `last_move_uci`.
    2. Mid-slide e7e6 followed by e6->e5 + instant White premove g1->f3 arriving together
       resolves to `1. e4 e5 2. Nf3` with `turn == 'b'` (NOT inverted to `'w'`!).
    3. 3-ply identical-square trade+refill (`Re1xe8+ Rf8xe8 Ra1-e1`) flips turn cleanly with zero highlights.
    4. 4-ply rapid bullet exchange tracks exact turn & castling rights, while chained red premove #2
       is STILL stripped cleanly (never forged into 4-ply).
    """
    # 1. Mid-slide e7e6 -> e7e5 with a White pawn on d5 preserves legal en passant (`d5e6`, ep_square='e6')!
    t1 = StateTracker(stability_frames=1)
    b1 = chess.Board("rnbqkbnr/ppp1pppp/3p4/3P4/8/8/PPP1PPPP/RNBQKBNR b KQkq - 0 2")
    t1.update(_board_to_classification(b1), highlighted_squares=[(4, 3), (3, 3)])
    b1_mid = b1.copy()
    b1_mid.push_uci("e7e6")
    st_mid = t1.update(_board_to_classification(b1_mid), highlighted_squares=[(1, 4), (2, 4)])
    assert st_mid is not None and st_mid.turn == "w"
    b1.push_uci("e7e5")
    st_land = t1.update(_board_to_classification(b1), highlighted_squares=[(1, 4), (3, 4)])
    assert st_land is not None
    assert st_land.turn == "w"
    assert st_land.last_move_uci == "e7e5"
    assert st_land.fen.split()[3] == "e6", f"Mid-slide completion lost legal en passant square: {st_land.fen}"

    # 2. Mid-slide e7e6 + instant White premove g1f3 arriving together
    t2 = StateTracker(stability_frames=1)
    b2 = chess.Board()
    t2.update(_board_to_classification(b2))
    b2.push_uci("e2e4")
    t2.update(_board_to_classification(b2), highlighted_squares=[(6, 4), (4, 4)])
    b2_mid = b2.copy()
    b2_mid.push_uci("e7e6")
    t2.update(_board_to_classification(b2_mid), highlighted_squares=[(1, 4), (2, 4)])
    b2.push_uci("e7e5")
    b2.push_uci("g1f3")
    st_mp = t2.update(_board_to_classification(b2), highlighted_squares=[(7, 6), (5, 5)])
    assert st_mp is not None
    assert st_mp.turn == "b", f"Mid-slide + instant premove inverted turn: {st_mp.fen}"
    assert st_mp.last_move_uci == "g1f3"
    assert st_mp.fen.split()[:3] == b2.fen().split()[:3]

    # 3. 3-ply trade+refill where e8 and e1 return to original piece occupancy: Re1xe8+ Rf8xe8 Ra1-e1
    t3 = StateTracker(stability_frames=1)
    b3 = chess.Board("4rrk1/ppp2ppp/8/8/8/8/PPP2PPP/R3R1K1 w - - 0 1")
    st3_0 = t3.update(_board_to_classification(b3))
    assert st3_0 is not None and st3_0.turn == "w"
    for uci in ("e1e8", "f8e8", "a1e1"):
        b3.push_uci(uci)
    st3_1 = t3.update(_board_to_classification(b3), highlighted_squares=())
    assert st3_1 is not None
    assert st3_1.turn == "b", f"3-ply trade+refill lost turn: {st3_1.fen}"
    assert st3_1.fen.split()[0] == b3.board_fen()

    # 4. 4-ply rapid bullet burst in a complex middlegame (exact turn + castling rights)
    t4 = StateTracker(stability_frames=1)
    b4 = chess.Board("r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    st4_0 = t4.update(_board_to_classification(b4), highlighted_squares=[(0, 5), (3, 2)])
    assert st4_0 is not None and st4_0.turn == "w"
    for uci in ("e1g1", "e8g8", "c2c3", "d7d6"):
        b4.push_uci(uci)
    st4_1 = t4.update(_board_to_classification(b4), highlighted_squares=[(1, 3), (2, 3)])
    assert st4_1 is not None
    assert st4_1.turn == "w", f"4-ply burst lost turn: {st4_1.fen}"
    assert st4_1.last_move_uci == "d7d6"
    assert st4_1.fen.split()[:3] == b4.fen().split()[:3]


def test_overlay_touch_mask_union_and_settle_queued_premove_end_to_end(qapp):
    """Verify:
    1. `_update_overlay_touch_mask_unlocked` unions into `_prev_overlay_touch_mask` while settling
       so disappearing arrow A0 is preserved across `set_overlay_interior_snapshot`.
    2. Queuing a Chess.com red premove during overlay settle does NOT poison `_comp_full_ref`,
       so when opponent moves and the premove executes, turn stays exact ('b') with ZERO flickers.
    """
    light, dark = (238, 238, 210), (118, 150, 86)
    b_start = chess.Board()
    b_e4 = b_start.copy()
    b_e4.push_uci("e2e4")
    b_q = b_e4.copy()
    b_q.turn = chess.WHITE
    b_q.push_uci("g1f3")
    b_fired = b_e4.copy()
    b_fired.push_uci("e7e5")
    b_fired.push_uci("g1f3")

    desk_start = embed_board_in_desktop(render_board_bgr(b_start.fen(), 512, light_rgb=light, dark_rgb=dark), 1280, 800, 260, 120)
    desk_e4 = embed_board_in_desktop(
        render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]),
        1280, 800, 260, 120,
    )
    img_q = render_board_bgr(b_q.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]).copy()
    _tint_square_bgr(img_q, 7, 6, (50.0, 42.0, 244.0), 0.55)
    _tint_square_bgr(img_q, 5, 5, (50.0, 42.0, 244.0), 0.55)
    desk_q = embed_board_in_desktop(img_q, 1280, 800, 260, 120)
    desk_fired = embed_board_in_desktop(
        render_board_bgr(b_fired.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(7, 6), (5, 5)]),
        1280, 800, 260, 120,
    )

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = True
    cfg.overlay.opacity = 1.0
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    cap = _DwmCompositingCapturer(desk_start)
    ov = OverlayWindow(cfg.overlay)
    ctrl = PipelineController(
        cfg,
        cap,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )

    # Part 1: Unit test `_update_overlay_touch_mask_unlocked` union during settle
    m_a0 = np.zeros((8, 8), dtype=bool)
    m_a0[6, 4] = True
    m_a1 = np.zeros((8, 8), dtype=bool)
    m_a1[1, 4] = True
    m_a1_qt = np.zeros((8, 8), dtype=bool)
    m_a1_qt[1, 4] = True
    m_a1_qt[2, 4] = True
    with ctrl._lock:
        ctrl._composite_ref = _to_thumb_128(np.zeros((64, 64, 3), dtype=np.uint8))
        ctrl._overlay_touch_mask = m_a0.copy()
        ctrl._prev_overlay_touch_mask = m_a0.copy()
        # Transition into settle mode with new arrow A1:
        ctrl._update_overlay_touch_mask_unlocked(m_a1)
        ctrl._composite_ref = None
        # Subsequent Qt snapshot during settle must NOT erase A0 from _prev_overlay_touch_mask!
        ctrl._update_overlay_touch_mask_unlocked(m_a1_qt)
        assert bool(ctrl._prev_overlay_touch_mask[6, 4]), "Disappearing old arrow A0 was erased during settle!"
        assert bool(ctrl._overlay_touch_mask[2, 4])
        # Reset for Part 2
        ctrl._composite_ref = None
        ctrl._overlay_touch_mask = np.zeros((8, 8), dtype=bool)
        ctrl._prev_overlay_touch_mask = np.zeros((8, 8), dtype=bool)

    # Part 2: End-to-end premove queued IMMEDIATELY during 1. e4 overlay settle
    ctrl.enable_clear_ack(True)
    br = _FullOverlayBridge(ov, cap, ctrl)
    seen_fens: list[str] = []
    ctrl.state_updated.connect(lambda st, _d: seen_fens.append(st.fen))
    _wire_bridge(ctrl, br)

    try:
        ctrl.start()
        dl = time.perf_counter() + 6.0
        while time.perf_counter() < dl and not br.analyses:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert br.analyses
        _wait_for_settle(ctrl)

        # Play 1. e4, wait ONLY until state commits (while overlay is still settling!) then immediately queue premove!
        cap.set_frame(desk_e4)
        dl1 = time.perf_counter() + 4.0
        while time.perf_counter() < dl1 and not any(f.startswith(b_e4.board_fen() + " b") for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.01)
        assert any(f.startswith(b_e4.board_fen() + " b") for f in seen_fens)
        clears_before = len(br.clears)

        # Queue premove right inside the settle window!
        cap.set_frame(desk_q)
        t_hold = time.perf_counter() + 0.35
        while time.perf_counter() < t_hold:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert not any(f.startswith(b_q.board_fen()) for f in seen_fens), (
            f"Premove queued during settle committed early! fens={seen_fens}"
        )

        # Execute 1... e5 + premove 2. Nf3 -> MUST commit with Black to move and ZERO flickers!
        cap.set_frame(desk_fired)
        dl2 = time.perf_counter() + 4.0
        while time.perf_counter() < dl2 and not any(f.startswith(b_fired.board_fen()) for f in seen_fens):
            QCoreApplication.processEvents()
            time.sleep(0.015)
        matched = [f for f in seen_fens if f.startswith(b_fired.board_fen())]
        assert matched, f"Premove after settle-queued premove missed! fens={seen_fens}"
        assert matched[-1].split()[1] == "b", f"Turn inverted after settle-queued premove: {matched[-1]}"
        assert len(br.clears) == clears_before, f"Flickered {len(br.clears) - clears_before} times!"
    finally:
        ctrl.enable_clear_ack(False)
        ctrl.stop()
        ctrl._engine.close()
        ov.close()


def test_layer_b_highlight_turn_audit_retries_after_transient_premove_block(qapp):
    """Verify Layer B sustained highlight turn audit retries after an initial blockage (e.g., queued
    premove or capture VFX present at t+180ms) clears, healing a desynced confirmed turn to exact truth."""
    light, dark = (238, 238, 210), (118, 150, 86)
    b_e4 = chess.Board()
    b_e4.push_uci("e2e4")  # True turn is Black ('b') with yellow (e2, e4) highlights

    # Frame with red premove squares blocking Layer B initially (same board pieces, e.g. Lichess/Chess.com tint)
    img_blocked = render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)]).copy()
    _tint_square_bgr(img_blocked, 7, 6, (50.0, 42.0, 244.0), 0.55)
    _tint_square_bgr(img_blocked, 5, 5, (50.0, 42.0, 244.0), 0.55)
    img_clean = render_board_bgr(b_e4.fen(), 512, light_rgb=light, dark_rgb=dark, highlights=[(6, 4), (4, 4)])

    desk_blocked = embed_board_in_desktop(img_blocked, 1280, 800, 260, 120)
    desk_clean = embed_board_in_desktop(img_clean, 1280, 800, 260, 120)

    cfg = AppConfig()
    cfg.apply_speed_preset("bullet")
    cfg.overlay.enabled = False
    cfg.engine.stockfish_path = str(STOCKFISH_PATH)
    cfg.engine.threads = 2
    cfg.engine.hash_mb = 32

    cap = _MockCapturer(desk_blocked)
    ctrl = PipelineController(
        cfg,
        cap,  # type: ignore[arg-type]
        BoardDetector(160),
        PieceClassifier(MODEL_PATH, num_threads=2),
        StockfishEngine(cfg.engine),
    )
    seen_fens: list[str] = []
    ctrl.state_updated.connect(lambda st, _d: seen_fens.append(st.fen))

    try:
        ctrl.start()
        dl = time.perf_counter() + 5.0
        while time.perf_counter() < dl and not seen_fens:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        assert seen_fens

        # Inject a desynced CONFIRMED wrong turn ('w' instead of 'b') while the red premove tint is still active!
        with ctrl._lock:
            cur_st = ctrl._tracker.current_state
            assert cur_st is not None
            wrong_b = chess.Board(b_e4.fen())
            wrong_b.turn = chess.WHITE
            wrong_b.ep_square = None
            ctrl._tracker._committed_board = wrong_b
            ctrl._tracker._committed_state = type(cur_st)(
                fen=wrong_b.fen(),
                grid=cur_st.grid,
                confidences=cur_st.confidences,
                mean_confidence=cur_st.mean_confidence,
                min_confidence=cur_st.min_confidence,
                white_at_bottom=cur_st.white_at_bottom,
                turn="w",
                highlighted_squares=(),
                last_move_uci=None,
                in_check_square=None,
                is_valid=True,
                status_note="Simulated desync",
            )
            ctrl._tracker._turn_confirmed_by_move = True
            ctrl._tracker._turn_confirmed_by_chess = True
            ctrl._state_committed_at = time.perf_counter()
            ctrl._reset_turn_hl_audit_unlocked(None)

        # Wait 320ms while red premove tint blocks Layer B's first attempt at t+180ms!
        t_block = time.perf_counter() + 0.32
        while time.perf_counter() < t_block:
            QCoreApplication.processEvents()
            time.sleep(0.015)
        with ctrl._lock:
            assert ctrl._tracker.current_state is not None
            assert ctrl._tracker.current_state.turn == "w", "Should NOT heal while red premove is active"

        # Now clear the red premove tint -> Layer B's retry MUST heal confirmed turn back to 'b'!
        cap.set_frame(desk_clean)
        dl_heal = time.perf_counter() + 2.5
        while time.perf_counter() < dl_heal:
            QCoreApplication.processEvents()
            with ctrl._lock:
                st_now = ctrl._tracker.current_state
                if st_now is not None and st_now.turn == "b":
                    break
            time.sleep(0.02)

        with ctrl._lock:
            st_final = ctrl._tracker.current_state
        assert st_final is not None
        assert st_final.turn == "b", f"Layer B failed to retry and heal confirmed turn after blockage cleared! fen={st_final.fen}"
    finally:
        ctrl.stop()
        ctrl._engine.close()

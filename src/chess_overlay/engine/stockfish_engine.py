"""Thread-safe, actively preemptible, progressive Stockfish UCI analysis manager."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.engine

from ..config import EngineConfig
from ..models import AnalysisResult, EngineLine, TurnColor

logger = logging.getLogger(__name__)


@dataclass
class _AnalysisJob:
    job_id: int
    fen: str
    white_at_bottom: bool
    depth: int
    movetime_ms: int
    use_movetime: bool
    multipv: int
    on_update: Callable[[AnalysisResult], None] | None


def _has_valid_promotion_budget(board: chess.Board) -> bool:
    """Verify per-color extra non-pawn pieces do not exceed missing pawns (Stockfish 19 crashes otherwise)."""
    for color in (chess.WHITE, chess.BLACK):
        pawns = len(board.pieces(chess.PAWN, color))
        extra = (
            max(0, len(board.pieces(chess.QUEEN, color)) - 1)
            + max(0, len(board.pieces(chess.ROOK, color)) - 2)
            + max(0, len(board.pieces(chess.BISHOP, color)) - 2)
            + max(0, len(board.pieces(chess.KNIGHT, color)) - 2)
        )
        if pawns + extra > 8:
            return False
    return True


def _pv_to_san(board: chess.Board, pv: list[chess.Move], max_moves: int = 8) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Convert UCI move list into (uci_moves, san_moves) safely."""
    scratch = board.copy(stack=False)
    ucis: list[str] = []
    sans: list[str] = []
    for mv in pv[:max_moves]:
        if scratch.halfmove_clock >= 150 or scratch.is_insufficient_material() or mv not in scratch.legal_moves:
            break
        ucis.append(mv.uci())
        sans.append(scratch.san(mv))
        scratch.push(mv)
    return tuple(ucis), tuple(sans)


def _snapshot_coherent_lines(
    lines_by_depth: dict[int, dict[int, EngineLine]],
    effective_multipv: int,
    allow_partial: bool = False,
) -> tuple[tuple[EngineLine, ...], int]:
    """Select the deepest coherent MultiPV snapshot without mixing moves across depths
    (eliminates duplicate moves when rank order swaps between depth D-1 and depth D)."""
    partial: tuple[EngineLine, ...] = ()
    for depth in sorted(lines_by_depth, reverse=True):
        bucket = lines_by_depth[depth]
        ordered: list[EngineLine] = []
        seen: set[str] = set()
        # A truncated update is usable only if it starts with the actual best move.
        for rank in range(1, effective_multipv + 1):
            line = bucket.get(rank)
            if not line or not line.best_uci or line.best_uci in seen:
                break
            seen.add(line.best_uci)
            ordered.append(line)
        if len(ordered) == effective_multipv:
            return tuple(ordered), depth
        if allow_partial and not partial and ordered:
            partial = tuple(ordered)
    return partial, partial[0].depth if partial else 0


class StockfishEngine:
    """Manages a dedicated background Stockfish UCI process with active UCI `stop` preemption & MultiPV."""

    def __init__(self, config: EngineConfig) -> None:
        self._config = self._clone_config(config)
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop_event = threading.Event()
        self._job_counter = 0
        self._latest_job: _AnalysisJob | None = None
        self._reconfigure_needed = False
        self._restart_needed = True

        self._engine: chess.engine.SimpleEngine | None = None
        self._launching_engine: chess.engine.SimpleEngine | None = None
        self._ready = False
        self._max_multipv: int | None = None
        self._active_analysis: chess.engine.SimpleAnalysisResult | None = None
        self._stop_requested = False
        self._engine_name: str = ""
        self._last_error: str = ""

        self._worker = threading.Thread(target=self._run_loop, name="StockfishWorker", daemon=True)
        self._wakeup.set()
        self._worker.start()

    @staticmethod
    def _clone_config(config: EngineConfig) -> EngineConfig:
        return EngineConfig(
            stockfish_path=config.stockfish_path,
            depth=config.depth,
            movetime_ms=config.movetime_ms,
            use_movetime=config.use_movetime,
            multipv=config.multipv,
            threads=config.threads,
            hash_mb=config.hash_mb,
        )

    @property
    def engine_name(self) -> str:
        return self._engine_name or "Stockfish"

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def is_running(self) -> bool:
        return self._ready and not self._stop_event.is_set()

    def _stop_active_analysis_unlocked(self) -> None:
        """Actively send UCI `stop` to an in-flight search (must be called while holding self._lock)."""
        active = self._active_analysis
        if active is not None and not self._stop_requested:
            try:
                active.stop()
                self._stop_requested = True
            except Exception:
                pass

    def _cancel_current_unlocked(self) -> None:
        self._job_counter += 1
        self._latest_job = None
        self._stop_active_analysis_unlocked()

    def update_config(self, config: EngineConfig) -> None:
        """Apply updated engine settings safely on the worker thread."""
        with self._lock:
            if self._config == config or self._stop_event.is_set():
                return
            path_changed = config.stockfish_path != self._config.stockfish_path
            opts_changed = (
                config.threads != self._config.threads
                or config.hash_mb != self._config.hash_mb
            )
            self._config = self._clone_config(config)
            self._cancel_current_unlocked()
            if path_changed:
                self._engine_name = ""
                self._restart_needed = True
            elif opts_changed:
                self._reconfigure_needed = True
        self._wakeup.set()

    def cancel_current(self) -> None:
        """Actively cancel any in-flight search immediately via UCI `stop`."""
        with self._lock:
            self._cancel_current_unlocked()

    def analyze_async(
        self,
        fen: str,
        white_at_bottom: bool,
        on_update: Callable[[AnalysisResult], None],
        *, min_lines: int = 1,
    ) -> int:
        """Schedule an asynchronous analysis; actively preempts any older search immediately."""
        with self._lock:
            if self._stop_event.is_set():
                raise RuntimeError("Stockfish engine is closed")
            self._job_counter += 1
            jid = self._job_counter
            cfg = self._config
            self._latest_job = _AnalysisJob(
                job_id=jid,
                fen=fen,
                white_at_bottom=white_at_bottom,
                depth=cfg.depth,
                movetime_ms=cfg.movetime_ms,
                use_movetime=cfg.use_movetime,
                multipv=max(cfg.multipv, min_lines),
                on_update=on_update,
            )
            self._stop_active_analysis_unlocked()
        self._wakeup.set()
        return jid

    def analyze_sync(self, fen: str, white_at_bottom: bool = True, timeout: float = 15.0) -> AnalysisResult:
        """Blocking convenience wrapper used for tests and one-shot queries."""
        done = threading.Event()
        holder: list[AnalysisResult] = []

        def _cb(res: AnalysisResult) -> None:
            holder.append(res)
            if res.is_final:
                done.set()

        job_id = self.analyze_async(fen, white_at_bottom, _cb)
        if not done.wait(timeout=timeout):
            with self._lock:
                if self._job_counter == job_id:
                    self._cancel_current_unlocked()
            raise TimeoutError(f"Stockfish analysis timed out after {timeout}s for FEN: {fen}")
        return holder[-1]

    def close(self) -> None:
        """Actively stop analysis, shut down worker thread, and guarantee no orphan stockfish.exe."""
        with self._lock:
            self._stop_event.set()
            self._cancel_current_unlocked()
            launching = self._launching_engine
        if launching is not None:
            self._kill_engine_process(launching)
        self._wakeup.set()
        # A callback can request shutdown on the worker itself. Its loop owns cleanup.
        if threading.current_thread() is self._worker:
            return
        self._worker.join(timeout=4.0)
        if self._worker.is_alive():
            self._kill_engine_process(self._engine)
            self._worker.join(timeout=1.0)

    @staticmethod
    def _kill_engine_process(eng: chess.engine.SimpleEngine | None) -> None:
        if eng is not None:
            try:
                eng.transport.kill()
            except Exception:
                logger.debug("Could not terminate Stockfish transport", exc_info=True)

    def _snapshot_config(self) -> EngineConfig:
        with self._lock:
            return self._clone_config(self._config)

    def _launch_uci(self, path: str, **kwargs) -> chess.engine.SimpleEngine:
        # python-chess constructs SimpleEngine before it waits for "uciok".
        # Publish the handle at that point so close() can interrupt a silent engine.
        owner = self

        class LaunchingEngine(chess.engine.SimpleEngine):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                with owner._lock:
                    if not owner._stop_event.is_set():
                        owner._launching_engine = self
                        return
                owner._kill_engine_process(self)

        try:
            return LaunchingEngine.popen_uci(path, **kwargs)
        except Exception:
            if not self._stop_event.is_set():
                self._kill_engine_process(self._launching_engine)
            raise
        finally:
            with self._lock:
                self._launching_engine = None

    def _start_engine_process(self) -> bool:
        self._close_engine_process()
        if self._stop_event.is_set():
            return False
        cfg = self._snapshot_config()
        path_str = cfg.stockfish_path
        try:
            if not path_str or not Path(path_str).is_file():
                self._last_error = f"Stockfish binary not found: {path_str or '(not configured)'}"
                logger.error(self._last_error)
                return False
            kwargs: dict = {}
            if sys.platform == "win32":
                below_normal = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
                kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW | below_normal
            engine = self._launch_uci(path_str, **kwargs)
            # Retain a killable handle throughout initialization and shutdown.
            self._engine = engine
            if self._stop_event.is_set():
                self._close_engine_process()
                return False
            name = str(engine.id.get("name", "Stockfish"))
            self._configure_uci_options(engine, cfg)
            self._last_error = ""
            with self._lock:
                if self._config.stockfish_path == path_str and not self._stop_event.is_set():
                    self._engine_name = name
                    self._ready = True
            logger.info("Started engine: %s (%s)", self._engine_name, path_str)
            return True
        except Exception as exc:
            if self._stop_event.is_set():
                self._close_engine_process()
                return False
            self._last_error = f"Failed to launch Stockfish: {str(exc) or type(exc).__name__}"
            logger.exception(self._last_error)
            self._close_engine_process()
            return False

    def _configure_uci_options(self, engine: chess.engine.SimpleEngine, cfg: EngineConfig) -> None:
        options = engine.options
        self._max_multipv = options["MultiPV"].max if "MultiPV" in options else 1
        opts: dict[str, int] = {}
        for name, value in (("Threads", cfg.threads), ("Hash", cfg.hash_mb)):
            if name in options:
                option = options[name]
                if option.min is not None:
                    value = max(value, option.min)
                if option.max is not None:
                    value = min(value, option.max)
                opts[name] = value
        if opts:
            engine.configure(opts)

    def _close_engine_process(self) -> None:
        eng = self._engine
        self._ready = False
        self._engine_name = ""
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                try:
                    eng.close()
                except Exception:
                    self._kill_engine_process(eng)
            finally:
                self._engine = None

    def _is_job_stale(self, job_id: int) -> bool:
        with self._lock:
            return self._stop_event.is_set() or job_id != self._job_counter

    def _emit_result(self, job: _AnalysisJob, result: AnalysisResult) -> None:
        if job.on_update is None or self._is_job_stale(job.job_id):
            return
        # Call consumers outside the lock so they can schedule, cancel or close.
        try:
            job.on_update(result)
        except Exception:
            logger.exception("Stockfish analysis callback failed")

    def _emit_error(self, job: _AnalysisJob, err_msg: str) -> None:
        turn_c: TurnColor = "b" if isinstance(job.fen, str) and " b " in job.fen else "w"
        self._emit_result(
            job,
            AnalysisResult(
                fen=job.fen,
                turn=turn_c,
                white_at_bottom=job.white_at_bottom,
                lines=(),
                depth=0,
                elapsed_ms=0.0,
                is_final=True,
                error=err_msg,
            )
        )

    def _run_loop(self) -> None:
        while True:
            self._wakeup.wait()
            self._wakeup.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                restart = self._restart_needed
                reconfig = self._reconfigure_needed
                job = self._latest_job
                self._restart_needed = False
                self._reconfigure_needed = False
                self._latest_job = None

            if restart or (self._engine is None and job is not None):
                if not self._start_engine_process():
                    if job is not None:
                        self._emit_error(job, self._last_error or "Stockfish failed to start")
                    continue
            elif reconfig and self._engine is not None:
                try:
                    self._configure_uci_options(self._engine, self._snapshot_config())
                except Exception as exc:
                    self._last_error = f"Failed to configure Stockfish: {str(exc) or type(exc).__name__}"
                    logger.exception(self._last_error)
                    self._close_engine_process()
                    if job is not None:
                        self._emit_error(job, self._last_error)
                    continue

            if job is None or self._is_job_stale(job.job_id):
                continue

            try:
                self._execute_job(job, retry_on_crash=True)
            except Exception as exc:
                # Malformed direct requests must not take down the worker.
                self._last_error = f"Engine analysis error: {str(exc) or type(exc).__name__}"
                logger.exception(self._last_error)
                self._emit_error(job, self._last_error)

        self._close_engine_process()

    def _execute_job(self, job: _AnalysisJob, retry_on_crash: bool = True) -> None:
        t0 = time.perf_counter()
        try:
            board = chess.Board(job.fen)
        except ValueError as exc:
            err = f"Invalid FEN syntax: {exc}"
            logger.warning("%s (%s)", err, job.fen)
            self._emit_error(job, err)
            return

        if not board.is_valid() or not _has_valid_promotion_budget(board):
            err = "Illegal chess position (rejected before Stockfish)"
            logger.warning("%s: %s", err, job.fen)
            self._emit_error(job, err)
            return

        turn_c: TurnColor = "w" if board.turn == chess.WHITE else "b"

        if board.is_game_over() or not any(board.legal_moves):
            self._last_error = ""
            res = AnalysisResult(
                fen=job.fen,
                turn=turn_c,
                white_at_bottom=job.white_at_bottom,
                lines=(),
                depth=0,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                is_final=True,
                error="",
            )
            self._emit_result(job, res)
            return

        if self._engine is None:
            self._emit_error(job, self._last_error or "Stockfish is not running")
            return

        legal_count = board.legal_moves.count()
        effective_multipv = max(1, min(job.multipv, legal_count, self._max_multipv or legal_count))
        # Fast path for forced single-legal-move positions (e.g. only king escape / only recapture):
        # returns in ~4-8ms with accurate evaluation instead of spending 300-1500ms!
        if legal_count == 1:
            limit = (
                chess.engine.Limit(time=min(job.movetime_ms / 1000.0, 0.045), depth=min(job.depth, 8))
                if job.use_movetime
                else chess.engine.Limit(depth=min(job.depth, 10))
            )
        else:
            # Hybrid limit when use_movetime=True: guarantees fast bullet/blitz response ceiling
            # while still stopping early on trivial mates/endgames once depth is hit!
            limit = (
                chess.engine.Limit(time=job.movetime_ms / 1000.0, depth=job.depth)
                if job.use_movetime
                else chess.engine.Limit(depth=job.depth)
            )

        lines_by_depth: dict[int, dict[int, EngineLine]] = {}
        fallback_bound_by_depth: dict[int, dict[int, EngineLine]] = {}
        # Sub-second movetimes (Bullet, Blitz, custom <1000ms) emit ONE crisp final result!
        stream_intermediate = (not job.use_movetime) or (job.movetime_ms >= 1000)
        first_emitted = False
        last_emit_time = 0.0
        last_emit_depth = 0
        last_checked_depth = 0
        last_emitted_uci = ""
        last_emitted_cp: int | None = None
        last_emitted_mate: int | None = None
        pending_switch_uci = ""
        pending_switch_streak = 0
        last_complete: tuple[EngineLine, ...] = ()

        try:
            if self._is_job_stale(job.job_id):
                return
            with self._engine.analysis(board, limit, multipv=effective_multipv) as analysis:
                with self._lock:
                    self._active_analysis = analysis
                    self._stop_requested = False
                    # Check if already superseded right before entering analysis
                    if self._stop_event.is_set() or job.job_id != self._job_counter:
                        self._stop_active_analysis_unlocked()
                        return

                for info in analysis:
                    if self._is_job_stale(job.job_id):
                        return

                    pv = info.get("pv")
                    score_pov = info.get("score")
                    if not pv or score_pov is None:
                        continue

                    # Strictly isolate Stockfish aspiration upperbound/lowerbound fail-low/fail-high lines
                    # so they NEVER overwrite or outrank an exact depth in Bullet/Blitz/Deep!
                    is_bound = bool(info.get("lowerbound") or info.get("upperbound"))
                    rank = int(info.get("multipv", 1))
                    depth = int(info.get("depth", 0))
                    if not 1 <= rank <= effective_multipv or depth < 0:
                        continue

                    nodes = int(info.get("nodes", 0))
                    nps = int(info.get("nps", 0))

                    white_score = score_pov.white()
                    mate_in = white_score.mate()
                    score_cp = None if mate_in is not None else white_score.score()

                    ucis, sans = _pv_to_san(board, pv, max_moves=8)
                    if not ucis:
                        continue

                    line_obj = EngineLine(
                        rank=rank,
                        uci_moves=ucis,
                        san_moves=sans,
                        score_cp=score_cp,
                        mate_in=mate_in,
                        depth=depth,
                        nodes=nodes,
                        nps=nps,
                    )
                    if is_bound:
                        fallback_bound_by_depth.setdefault(depth, {})[rank] = line_obj
                        continue

                    bucket = lines_by_depth.setdefault(depth, {})
                    bucket[rank] = line_obj

                    if len(bucket) < effective_multipv:
                        continue
                    # Keep the last coherent tuple if a later rank swap temporarily
                    # duplicates a move at the same depth.
                    ordered, snap_depth = _snapshot_coherent_lines(
                        {depth: bucket}, effective_multipv, allow_partial=False
                    )
                    if not ordered or (last_complete and snap_depth < last_complete[0].depth):
                        continue
                    last_complete = ordered
                    if not stream_intermediate or job.on_update is None:
                        continue
                    now = time.perf_counter()
                    elapsed_s = now - t0
                    # Never emit an intermediate update at target depth (final emit follows immediately!)
                    if snap_depth >= job.depth:
                        continue

                    top = ordered[0]
                    if not first_emitted:
                        # Deep mode first display: require tactically solid depth >= 14
                        # (or depth >= 12 once >= 400ms elapsed).
                        if snap_depth >= 14 or (snap_depth >= 12 and elapsed_s >= 0.40):
                            first_emitted = True
                            last_emit_time = now
                            last_emit_depth = snap_depth
                            last_checked_depth = snap_depth
                            last_emitted_uci = top.best_uci
                            last_emitted_cp = top.score_cp
                            last_emitted_mate = top.mate_in
                            pending_switch_uci = ""
                            pending_switch_streak = 0
                            self._emit_result(
                                job,
                                AnalysisResult(
                                    fen=job.fen,
                                    turn=turn_c,
                                    white_at_bottom=job.white_at_bottom,
                                    lines=ordered,
                                    depth=snap_depth,
                                    elapsed_ms=elapsed_s * 1000.0,
                                    is_final=False,
                                )
                            )
                        continue

                    # Count Rank #1 switch stability strictly ONCE per distinct new depth!
                    if snap_depth > last_checked_depth:
                        last_checked_depth = snap_depth
                        if top.best_uci != last_emitted_uci:
                            if top.best_uci == pending_switch_uci:
                                pending_switch_streak += 1
                            else:
                                pending_switch_uci = top.best_uci
                                pending_switch_streak = 1
                        else:
                            pending_switch_uci = ""
                            pending_switch_streak = 0

                    # Throttle intermediate refinements (>= 600ms AND >= 3 plies deeper) with strong hysteresis
                    if snap_depth < last_emit_depth + 3 or (now - last_emit_time) < 0.60:
                        continue

                    if top.best_uci != last_emitted_uci:
                        sign = 1 if turn_c == "w" else -1
                        gain = 0
                        if top.score_cp is not None and last_emitted_cp is not None:
                            gain = (top.score_cp - last_emitted_cp) * sign
                        mate_upgrade = top.mate_in is not None and (top.mate_in * sign) > 0 and last_emitted_mate is None
                        # Only switch Rank #1 mid-search for a real tactical gain (never 0-5cp ties!)
                        if not (mate_upgrade or gain >= 25 or (pending_switch_streak >= 3 and gain >= 10)):
                            continue

                    last_emit_time = now
                    last_emit_depth = snap_depth
                    last_emitted_uci = top.best_uci
                    last_emitted_cp = top.score_cp
                    last_emitted_mate = top.mate_in
                    pending_switch_uci = ""
                    pending_switch_streak = 0
                    self._emit_result(
                        job,
                        AnalysisResult(
                            fen=job.fen,
                            turn=turn_c,
                            white_at_bottom=job.white_at_bottom,
                            lines=ordered,
                            depth=snap_depth,
                            elapsed_ms=elapsed_s * 1000.0,
                            is_final=False,
                        )
                    )
        except chess.engine.EngineTerminatedError:
            self._last_error = "Stockfish terminated unexpectedly; restarting..."
            logger.warning(self._last_error)
            self._close_engine_process()
            if retry_on_crash and not self._is_job_stale(job.job_id) and self._start_engine_process():
                self._execute_job(job, retry_on_crash=False)
                return
            self._emit_error(job, self._last_error)
            return
        finally:
            with self._lock:
                self._active_analysis = None

        if self._is_job_stale(job.job_id):
            return

        ordered = last_complete
        if not ordered:
            ordered, _ = _snapshot_coherent_lines(lines_by_depth, effective_multipv, allow_partial=True)
        if not ordered:
            ordered, _ = _snapshot_coherent_lines(fallback_bound_by_depth, effective_multipv, allow_partial=True)
        if not ordered:
            self._last_error = "Stockfish returned no legal principal variation"
            self._emit_error(job, self._last_error)
            return
        final_res = AnalysisResult(
            fen=job.fen,
            turn=turn_c,
            white_at_bottom=job.white_at_bottom,
            lines=ordered,
            depth=ordered[0].depth,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            is_final=True,
        )
        self._last_error = ""
        self._emit_result(job, final_res)

# ChessVision Overlay 1.4.0 validation

## Windows test results

| Environment | Result |
|---|---|
| Fresh Windows x64 source install, Python 3.12.16, Stockfish 19 | 474 tests passed in 106.96 s. The default run excludes the live capture check. |
| Python 3.12.10, Stockfish dev-20261213-1fc0bfe2 | 475 tests passed in 100.76 s, including the live capture check. |
| Upgrade from 1.3.5 with pip | Package metadata and imported version both reported 1.4.0. ONNX inference and the Stockfish UCI handshake passed. |
| Startup and exit with a simulated desktop | The app analyzed the opening position and the reply to 1.e4, saved temporary settings and stopped both workers. |

The suites overlap. The one additional test reads a 128 × 128 screen region in memory. All pointer input was simulated. No game service was involved.

## Simulated games

The [game harness](scripts/stress_overlay.py) ran the detector, ONNX model, tracker, Stockfish, controller and Qt interface against rendered boards. It checked the position, side, move legality, move count and destination coordinates, including fast replies and focus interruptions. It also checked the final result and shutdown. All 28 runs reached a game result, with **493 verified inputs in 972 half-moves** and no duplicate inputs.

| Engine and load | Games | Half-moves | Inputs | Median wait | 95th percentile |
|---|---:|---:|---:|---:|---:|
| Stockfish 19 | 6 | 159 | 81 | 78 ms | 125 ms |
| Development engine | 6 | 261 | 132 | 70.5 ms | 109 ms |
| Four concurrent development instances | 16 | 552 | 280 | 78 ms | 109–115.3 ms |

The waits measure time from the harness starting to wait for the next move until the simulated pointer receives it. They exclude physical screen capture, pointer travel and website latency. The harness used depth 8, one engine thread, 400–576 px boards, both orientations and a seeded legal opponent. Concurrent results give the range across four processes. Some games repeat the same seed.

[Replay checks](scripts/replay_checks.py) matched 1,800 legal single-move transitions. A transient frame during 1.e4 recovered with one input. In a separate test, delaying the arrow repaint by 20–160 ms reproduced a brief blank overlay in 2 of 12 runs with a queued knight move. After the fix, all 24 delayed runs passed. The [regression tests](tests/test_stress_pipeline.py) cover both visible and covered destination squares.

## Recognition limits

**Aim for a board at least 320 px wide and verify the position and turn before use.** Size alone cannot guarantee recognition.

| Synthetic sample | Exact boards | Incorrect squares |
|---|---:|---:|
| Four styles, 315–705 px, JPEG compression, coordinates and last-move highlights | 96 / 96 | 0 / 6,144 |
| Six styles, 12 sizes from 160 to 369 px, both orientations | 824 / 864 | 45 / 55,296 |

All 96 positions in the first sample had the correct confirmed turn. The second sample measures raw classification before tracking. All 40 imperfect boards were 160–255 px wide. The 288 examples at 281, 315, 351 and 369 px were exact. Changing the resize method for small squares reduced the raw errors from 81 to 45 on this sample. The model weights stayed the same.

A synthetic sample cannot cover every theme, capture driver, physical display or animation. A screenshot can also omit history needed for castling, repetition or the exact order of missed moves. Global shortcut registration, physical clicks and monitor hot-plugging were simulated.

## Component timings

These timings came from hidden Qt windows using the Windows platform plugin and a synthetic 816 px board. Each row measures an individual operation. System load and hardware affect the results.

| Operation | Median | 95th percentile |
|---|---:|---:|
| HUD redraw | 6.04 ms | 7.90 ms |
| HUD score change | 1.59 ms | 2.10 ms |
| Verify locked board | 13.15 ms | 15.36 ms |
| Classify after a small pixel change | 4.31 ms | 5.04 ms |
| Classify identical cached frame | 0.071 ms | 0.099 ms |

### Comparison with 1.3.5

The same process alternated between the two classifiers for 30 rounds on a 512 px board. Each classifier used two inference threads. The table shows median time per call. The final build spent about 0.007 ms more on repeated two-square updates. Variation between runs was larger than some of these differences.

| Operation | 1.3.5 | 1.4.0 |
|---|---:|---:|
| Full board with an empty cache | 14.48 ms | 14.37 ms |
| Identical frame | 0.028 ms | 0.030 ms |
| Repeated update of two squares | 0.148 ms | 0.155 ms |

## Reproduce

Follow the [Windows verification instructions](README.md#development-and-verification). The test setup downloads 120 SVG fixtures. The default suite omits the live capture check. Run the four concurrent game checks in separate PowerShell sessions with `--games 4 --plies 80` and `--seed` values of 135, 235, 335 and 435. For native rendering measurements, set `$env:QT_QPA_PLATFORM = "windows"` for the `scripts.release_checks` invocation only. Engine versions and load can change the exact games and timings.

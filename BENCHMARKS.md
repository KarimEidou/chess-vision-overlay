# Historical ChessVision component benchmarks

These measurements describe an earlier development build. See [current release validation](VALIDATION.md) for the Windows stress tests, model accuracy and timing limits of the current checkout.

Compared the original Windows v1.2.4 source from the supplied ZIP with this modified build on the same machine. These are component measurements. Stockfish search time, display refresh, capture latency and website response time are separate. The 2× goal was met for several repeated operations. It was not met across all features.

| Median operation time | Original | Updated | Speedup |
|---|---:|---:|---:|
| Full board, empty classification cache | 29.04 ms | 15.59 ms | 1.86× |
| Same full board, warm cache | 29.67 ms | 2.27 ms | 13.06× |
| Cycle through three positions, warm cache | 89.48 ms | 6.58 ms | 13.59× |
| Repeated two-square update | 1.169 ms | 0.128 ms | 9.11× |
| Different thumbnail comparison | 0.0708 ms | 0.0402 ms | 1.76× |
| Unchanged thumbnail comparison | 0.0719 ms | 0.00354 ms | 20.32× |
| Thumbnail standard deviation | 0.1187 ms | 0.00419 ms | 28.33× |

The classifier reuses raw model outputs for up to 256 exact RGB patches. It still applies the current calibration. New pixels require fresh inference. This trades a small amount of memory for speed. The cache starts empty at launch. The cold timing excludes model loading. The thumbnail comparison uses a fast maximum difference check followed by exact per-square counts for changed frames.

| Raw recognition before state tracking | Original | Updated |
|---|---:|---:|
| 24 development boards, wrong squares | 6 / 1,536 | 0 / 1,536 |
| Development boards entirely correct | 18 / 24 | 24 / 24 |
| 64 additional boards, wrong squares | 16 / 4,096 | 8 / 4,096 |
| Additional boards entirely correct | 48 / 64 | 56 / 64 |
| Additional square accuracy | 99.61% | 99.80% |

The first sample identified a king/queen ambiguity and informed the zoom check. The separate sample used four other positions, both orientations, four themes, JPEG quality 88 and sizes of 387 and 640 pixels. Both samples are synthetic. Neither establishes live-game accuracy. The existing state tracker can already correct some raw errors.

All 146 original tests passed before and after. All nine new tests passed. The updated suite passed 155/155. The original suite had zero observed failures, so no relative decrease in test failures can be claimed. The new tests cover turn selection, both orientations, duplicate prevention, input packets, stale and illegal moves, promotions, focus loss, cache eviction, thumbnail equivalence, HUD controls and real Stockfish with a mock mouse. No real mouse input was sent to a live board. There is no measured doubling of end-to-end reliability, engine strength or overall performance.

## Reproduction

Use the installed development dependencies. From the updated project directory, run the same benchmark twice. First point PYTHONPATH at the original extracted src directory and the current directory, then at the updated src directory and the current directory. Keep the same interpreter, tests and assets. Timings are medians of seven batches, with iteration counts in the script. The additional accuracy sample was run separately without timing.

```powershell
$env:PYTHONPATH = "src;."
.venv\Scripts\python.exe -m scripts.benchmark_overlay
.venv\Scripts\python.exe -m pytest -q
```

The original comparison files and local output logs are excluded from the source release.

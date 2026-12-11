# CUDA stack friction and broad-phase benchmark

## Run the stacks demo

The optional `friction` field on an S72 `SCENE` is a finite, nonnegative Coulomb coefficient. A missing field gives μ = 0. The generator gives new stacks scenes μ = 0.6. Pass `--friction 0` to generate a baseline.

```powershell
.\bin\main.exe --no-debug --scene .\benchmarks\avbd\stable_stacks_no_gaps.s72
```

The close-up demo contains four two-box stacks that start with touching faces and rest on the platform. All four stayed upright over 1,200 steps at `dt = 1/60`. Pass `--no-gaps` when generating a stacks scene to use the same initialization. The three- and eight-box-high test scenes still toppled when started with touching faces.

The larger demo has 25 four-box stacks made from 16 m cubes. It uses the same friction coefficient and a gap-free start. The stacks stayed upright in three 1,200-step headless runs.

```powershell
.\bin\main.exe --no-debug --scene .\benchmarks\avbd\big_stacks_no_gaps.s72
```

The solver schedules manifolds by dynamic endpoint and runs four velocity-level sweeps. Each point accumulates a two-axis tangential impulse within the step. The solver caps its magnitude at `friction * dt * max(normal_lambda, 0)` and applies the impulse change to the two bodies. μ = 0 skips the friction schedule and kernels.

## Solver verification

The CUDA test restarted each case from the same poses and velocities at `dt = 1/60`. The single box started at 3 m/s horizontally. All three boxes in the stack started at 0.6 m/s horizontally, with a small offset between consecutive boxes.

| Case | Steps | Final maximum horizontal speed, μ = 0 → 0.6 | Final maximum horizontal drift, μ = 0 → 0.6 |
| --- | ---: | ---: | ---: |
| Sliding box | 120 | 3.00 → <0.001 m/s | 6.00 → 0.84 m |
| Three-box stack | 240 | 1.98 → 0.28 m/s | 3.68 → 0.59 m |

The platform position, orientation, linear velocity, and angular velocity were checked at every step and stayed fixed. Headless smoke tests also checked that the generated stacks scene loaded with μ = 0.6 and the original one-body scene loaded with μ = 0. [Solver check log](results/friction_checks.log)

## Controlled friction A/B

The RTX 3060 ran the 10,000- and 60,000-box scenes headlessly, with validation off, for 600 physics steps per fresh process. Each size and coefficient ran twice. Within each size, the scene records were identical after normalizing the friction field. Both modes used fixed Morton bounds, a fixed 1/60 s timestep, 12 normal solver iterations, no sleeping, and identical rendering settings at 800 × 540 with 2048-pixel shadows. The 60,000-box runs used the existing fixed-bounds scene. The 10,000-box scene was generated with its 0.75 m box size, 16-box stack height, and shadow settings.

Each row below averages steps 421–600 across both repeats. Candidate counts come from `pairCount` directly after traversal. Median and p95 are computed across all dynamic bodies at each step, including boxes that have left the slab, then averaged over the batch. The off-platform measure counts boxes whose centers are outside the slab's horizontal footprint or below its top face at that step. The CSV also gives the two component counts. Timing for `AVBD_step()` includes the normal solve and output transforms. It excludes the body-state download and speed reduction used for stability profiling. Friction scheduling includes host coloring, scratch allocation when needed, and the schedule upload call. Traversal and friction solve are CUDA event durations. Friction solve includes the accumulator reset and four sweeps.

| Boxes | μ | Candidate pairs | Active manifolds | Contact points | Median speed (m/s) | p95 speed (m/s) | Outside or below |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0 | 16,310 | 7,726 | 21,543 | 3.106 | 7.329 | 4,182.2 |
| 10,000 | 0.6 | 54,265 | 23,818 | 43,300 | 0.095 | 0.309 | 9.5 |
| 60,000 | 0 | 210,383 | 85,154 | 171,182 | 1.637 | 6.538 | 12,171.6 |
| 60,000 | 0.6 | 351,215 | 153,027 | 267,142 | 0.110 | 0.337 | 27.5 |

| Boxes | μ | Traversal (ms) | Prediction + broad phase (ms) | `AVBD_step()` wall (ms) | Friction schedule (ms) | Friction solve (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 0 | 4.18 | 4.49 | 6.43 | 0 | 0 |
| 10,000 | 0.6 | 3.69 | 3.99 | 9.96 | 0.34 | 0.73 |
| 60,000 | 0 | 27.22 | 27.76 | 40.85 | 0 | 0 |
| 60,000 | 0.6 | 26.57 | 27.11 | 55.97 | 2.48 | 3.94 |

Friction reduced late p95 horizontal speed by 95–96% and kept many more boxes on the platform. Late candidate pairs increased 3.33× at 10,000 boxes and 1.67× at 60,000 boxes, with more active manifolds and contact points. In steps 61–120, friction produced fewer candidates and fewer active manifolds while also keeping more boxes on the platform. At 60,000 boxes the late traversal cost was similar between modes, even though the friction run emitted substantially more pairs and took 15.12 ms longer per physics step overall. No runs reported a pair-buffer overflow. [A/B plot (PDF)](results/friction_ab.pdf) · [60-step batch CSV](results/stacks_batches.csv) · [Run status](results/stacks_runs.csv)

## Morton bounds at 60,000 boxes

The fixed and dynamic scenes had identical records after normalizing `mortonBounds.dynamic`. I used the existing pre-friction executable to capture the paired 600-step series without a rebuild. The runs diverged in steps 61–120. Across steps 421–600, fixed bounds averaged **28.54 ms** for prediction and broad phase versus **45.54 ms** with dynamic bounds. [Bounds plot (PDF)](results/fixed_vs_dynamic_60k.pdf) · [Bounds CSV](results/bounds_60k.csv)

## Fixed-bounds body-count scaling

The sweep used the first μ = 0 run at each size and steps 421–600 throughout. The configured stack height was 16 at all five sizes. At 5,000 boxes, the last stack held eight boxes to reach the exact requested count.

| Boxes | `AVBD_step()` wall (ms) | Prediction + broad phase (ms) |
| ---: | ---: | ---: |
| 5,000 | 3.29 | 2.32 |
| 10,000 | 6.45 | 4.53 |
| 30,000 | 20.09 | 14.07 |
| 60,000 | 41.11 | 27.95 |
| 100,000 | 68.92 | 45.08 |

[Scaling plot (PDF)](results/fixed_bounds_scaling.pdf) · [Scaling CSV](results/scaling.csv)

## Candidate counts and traversal at 60,000 boxes

A separate 600-step run used `--profile-frame` on the original fixed-bounds scene with μ = 0. Candidates rose from 55,490 in steps 1–60 to 250,647 in steps 241–300 while traversal rose from 5.63 to 26.50 ms. Candidates then fell to 200,612 in steps 541–600, while traversal held at 27.07 ms. The number of emitted overlaps explains only part of the traversal cost. The A/B baseline also showed fewer active contacts and increasing numbers of boxes outside or below the platform as its candidate count fell. [Candidate and traversal CSV](results/candidates_60k_fixed.csv) · [Raw profile](results/candidates_60k_fixed.log)

## Frozen-snapshot subtree pruning

On the RTX 3060, the 10,000- and 100,000-box fixed-bounds scenes ran for 480 physics steps at 1/60 s with friction disabled. For each scene, the benchmark froze the resulting poses and built one LBVH. All four traversal configurations shared its AABBs, Morton order, and hierarchy. The original kernel and node layout came from commit `075efd7`. The pruned version came from `24bf886`.

Each configuration ran 12 warm-up launches and 80 measured launches in interleaved order. CUDA events enclosed traversal alone. For each snapshot, the benchmark downloaded the candidate pairs, sorted the full lists by body IDs, and compared them element by element across all four configurations. The lists matched exactly. [Timing CSV](results/traversal_pruning_block_sweep.csv)

| Dynamic boxes | Threads per block | Candidate pairs | Before pruning (ms) | After pruning (ms) | Saved (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10,000 | 128 | 15,614 | 3.8376 | 1.0460 | 2.7916 | 3.67× |
| 10,000 | 256 | 15,614 | 3.8472 | 1.0889 | 2.7583 | 3.53× |
| 100,000 | 128 | 385,903 | 42.1243 | 12.8983 | 29.2260 | 3.27× |
| 100,000 | 256 | 385,903 | 41.0249 | 12.0819 | 28.9430 | 3.40× |

At 256 threads, the pruned kernel was 6.3% faster on the 100,000-box snapshot and 4.1% slower on the 10,000-box snapshot. The launch width changes how CUDA schedules the queries. The pruning rule and the candidate pairs stay the same.

### 64-thread follow-up

The follow-up regenerated the step-480 snapshots and tested 64, 128, and 256 traversal threads per block on each one. The six kernel configurations shared each snapshot and used the same timing method as above. All six sorted candidate-pair lists matched exactly for each scene. [Timing CSV with before and after values](results/traversal_pruning_64_128_256.csv)

| Dynamic boxes | Candidate pairs | Pruned at 64 (ms) | Pruned at 128 (ms) | Pruned at 256 (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 10,000 | 15,803 | 1.0742 | 1.0452 | 1.0296 |
| 100,000 | 387,971 | 11.4301 | 12.6249 | 12.0739 |

At 100,000 boxes, the 64-thread launch saved 0.64 ms (5.3%) versus 256 threads. The 10,000-box means were within 0.05 ms of each other. The app uses 256 threads per block.

## Reproduce

Build the main executable in an x64 Visual Studio Developer shell. The benchmark script reruns timings, candidate-pair counts, and contact counts and writes them to `outputs/avbd/timing_only`. The motion and platform statistics in this report come from the original runs. With Matplotlib available, the plot script regenerates the published figures from those saved data and logs.

```powershell
node Maekfile.js --rebuild-cuda bin/main.exe
python -B benchmarks/avbd/run_stacks.py --repeats 2
python -B benchmarks/avbd/plot_results.py
```

For the targeted CUDA physics checks, link the harness with the CUDA solver objects from that build.

```powershell
cl.exe /nologo /EHsc /std:c++20 /O2 /MD /I. /I"$env:CUDA_PATH\include" /Foobjs/friction_checks.obj /Feobjs/friction_checks.exe benchmarks/avbd/friction_checks.cpp objs/PhysicsStep.obj objs/PhysicsSystem.obj objs/mat4.obj /link /LIBPATH:"$env:CUDA_PATH\lib\x64" cudart.lib
.\objs\friction_checks.exe
```

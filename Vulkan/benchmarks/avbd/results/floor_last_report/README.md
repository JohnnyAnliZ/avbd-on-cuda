# Floor-last traversal experiments

Live measurements use the RTX 3060 and the floor-last implementation in `3238d3b`. A benchmark executable adds a floor-last toggle, an `AVBD_step host` NVTX range, and an optional pose dump. The live runs started in fresh processes with 100,000 touching 0.75 m boxes in 100-high stacks, friction 0.6, a fixed 1/60 s timestep, six normal iterations, four friction sweeps, and 256 threads per traversal block. All runs used the same headless rendering settings. Each series covers 600 steps in 60-step batches. The live runs used one trial per configuration and recorded zero pair-buffer overflows.

## Measurements

| Live 100k configuration | GPU traversal, ms | Physics wall, ms | Candidate pairs |
| --- | ---: | ---: | ---: |
| Fixed bounds, floor-last off | 8.78 | 26.15 | 319,475 |
| Fixed bounds, floor-last on | 5.03 | 21.71 | 313,403 |
| Dynamic bounds, floor-last on | 0.85 | 17.73 | 311,707 |

The table averages steps 421–600. The shaded collapse window covers steps 121–300 and contains the peak candidate count. Exact pair-set comparisons use identical input poses because live simulations can evolve differently when collision ordering changes.

- Floor-last improved frozen traversal by 11.06× at 10k and 9.04× at 100k. Subtree pruning was enabled in both modes. Both sorted unordered pair lists matched at each size, with 15,803 and 387,971 pairs respectively. [Figure](02_frozen_floor_last.pdf) · [Data](02_frozen_floor_last.csv)
- On the same saved step-480 poses at 100k, both bounds modes used floor-last and emitted the same 314,036 unordered pairs. Dynamic bounds cut mean traversal time from 5.56 to 0.95 ms over 80 timed launches per mode. [Data](03_frozen_morton_bounds.csv)
- Scaling uses dynamic bounds and floor-last at every size, with the same 100-high stack construction rules. The updated scaling figure shows the mean and range of two runs at each size, using steps 421–600. Neither trial reported a pair-buffer overflow. The 100k dynamic-bounds breakdown comes from a separate Nsight capture with the same scene settings and step window. Host wall time overlaps CUDA activity. Vulkan pass time was not measured. [Scaling](04_scaling_repeat.pdf) · [Per-trial data](04_scaling_trials.csv) · [Dynamic-bounds breakdown](04_100k_breakdown_dynamic.pdf) · [Fixed-bounds breakdown](04_100k_breakdown.pdf)

## Nsight Systems

The matched timeline figure uses the same step in both captures. It aligns time zero to the start of the 480th `AVBD_step host` NVTX range and uses the same millisecond scale for both panels. The highlighted kernel is `findPotentialCollisions`. [Timeline](05_nsys_step480.pdf) · [Data](05_nsys_step480.csv)

To reproduce the UI view, open `nsys_floor_off_fixed.nsys-rep` and `nsys_floor_on_fixed.nsys-rep` from `outputs/avbd/floor_last_report` in Nsight Systems. In each report, locate the 480th `AVBD_step host` range, expand the CUDA GPU stream track, and show a 26.5 ms window starting at that range. Capture the CPU NVTX and CUDA kernel rows together at the same zoom.

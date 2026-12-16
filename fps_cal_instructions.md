# FPS Calculation Logic in SCOUT-SLAM / WildGS

This document outlines how the Frames Per Second (FPS) statistics are calculated and tracked across the system's multithreaded architecture. The relevant implementation spans `src/slam.py`, `src/tracker.py`, and `src/mapper.py`.

## Overview of FPS Metrics

The system calculates three distinct FPS metrics at the end of a sequence run:
1. **Tracking FPS**: The raw processing speed of the tracking thread (camera localization, optical flow, frontend BA).
2. **Mapping FPS**: The raw processing speed of the mapping thread (Gaussian Splatting optimization, densification, pruning).
3. **Whole Pipeline FPS**: The end-to-end wall-clock throughput of the system.

These metrics are calculated as `Total Frames / Time`, where the definition of "Time" varies depending on the context to isolate true computational performance from multithreading synchronization waits.

---

## 1. Thread-Specific Active Time (Tracker & Mapper)

Because the Tracker and Mapper run in parallel processes (communicating via a `multiprocessing.Pipe`), one thread will frequently wait for the other. To accurately measure their true computational throughput, their FPS must exclude idle time spent waiting on the pipe.

### Tracker Active Time
In `src/tracker.py`:
- The tracker measures the total wall-clock time from start to finish (`time.time() - overall_start`).
- However, when the tracker sends a keyframe to the mapper, it waits for an acknowledgment (`self.pipe.recv()`). The time spent blocked in this `recv()` call is accumulated into a `wait_time` variable.
- Final formula: `active_time = (time.time() - overall_start) - wait_time`

### Mapper Active Time
In `src/mapper.py`:
- Similar to the tracker, the mapper records its `overall_start`.
- The mapper constantly waits for new frames/keyframes from the tracker via `self.pipe.recv()`. The duration of this blocking call is accumulated into the mapper's `wait_time`.
- Final formula: `active_time = (time.time() - overall_start) - wait_time`

By subtracting `wait_time`, the system computes the exact amount of CPU/GPU time the respective threads spent actively processing data.

---

## 2. FPS Calculation Implementation

The actual FPS derivation occurs in the main orchestrator (`src/slam.py`) after both threads conclude:

```python
# Tracking FPS
tracking_time = getattr(self.tracker, 'active_time', end_time - start_time)
tracking_fps = len(self.stream) / tracking_time if tracking_time > 0 else 0

# Mapping FPS
mapping_time = getattr(self.mapper, 'active_time', end_time - start_time)
mapping_fps = len(self.stream) / mapping_time if mapping_time > 0 else 0

# Overall Pipeline FPS
pipeline_time = end_time - start_time
pipeline_fps = len(self.stream) / pipeline_time if pipeline_time > 0 else 0
```

*Note: The calculation divides the **Total Dataset Frames (`len(self.stream)`)** by the respective times, rather than just the number of keyframes processed. This is the standard metric for SLAM throughput (e.g., "The system processes a 30fps video in real-time").*

---

## Verification & Soundness

**Is the current logic sound? Yes.**

1. **Isolation of Bottlenecks**: The use of `wait_time` deduction is the correct and standard approach for benchmarking multi-process systems. If the mapper is extremely slow (e.g., 5 FPS), it forces the tracker to sit idle waiting for the pipe. If we did not deduct `wait_time`, the tracking FPS would artificially appear as 5 FPS. The current logic correctly reveals the true standalone speed of the tracker (e.g., 20+ FPS) regardless of the mapper's speed.
2. **End-to-End Metric**: The `Whole Pipeline FPS` uses raw wall-clock time (`end_time - start_time`). This correctly reflects the actual real-world throughput experienced by a user running the system, representing the upper bound dictated by the slowest thread and any IPC (Inter-Process Communication) overhead.
3. **Fallbacks**: The use of `getattr(..., 'active_time', fallback)` ensures the code won't crash if the thread terminates unexpectedly before assigning the attribute.

This exact logic structure can be safely ported to the WildGS repository to achieve accurate ablation and performance benchmarking.


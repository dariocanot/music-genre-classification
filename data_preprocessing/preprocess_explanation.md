# FMA Dataset Preprocessing Pipeline

## Summary

Adds a preprocessing script that converts raw MP3 files into Log-Mel spectrogram arrays ready for ML model training. The script handles audio loading, feature extraction, parallelization, fault-tolerant caching, and final dataset serialization in a single pipeline.

---

## Motivation

Training audio classification models directly from MP3 files at runtime is slow and wasteful. This script performs all the heavy lifting once: resampling audio, computing spectrograms, and splitting tracks into fixed-size segments.

---

## What the Script Does

### 1. Metadata Loading
Reads `tracks.csv` from the FMA metadata folder. This file uses a two-level column header (e.g. `set/subset`, `track/genre_top`). The script filters down to the **FMA-small** subset (8 genres, ~8,000 tracks) and drops any tracks missing a genre label. Genres are encoded as integer indices and the mapping is preserved in the output files.

### 2. Audio Feature Extraction
Each 30-second MP3 is:
- Resampled to **22,050 Hz** mono
- Padded or cropped to a fixed length of exactly 30 seconds
- Split into **10 non-overlapping segments** of 3 seconds each

The result per segment is a 2D array of shape `(frames, mel_bands)`, stored as `float32`.

### 3. Caching
Processing is expensive, so each track's result is immediately saved as an individual `.npz` file under `data/fma_cache/`. On re-runs, already-cached tracks are skipped automatically. This means:
- Interrupted runs can be **resumed** without reprocessing completed tracks
- Parallel workers write to separate files, avoiding race conditions

The cache directory is automatically deleted once the final output files have been assembled.

### 4. Parallel Processing
Audio processing is distributed across all available CPU cores using Python's `multiprocessing.Pool`. The number of workers is configurable via `--num_workers`. Progress is tracked with a `tqdm` progress bar.

### 5. Output Files
After processing, three dataset files are written to :

```
data/
  fma_mel_training.npz
  fma_mel_validation.npz
  fma_mel_test.npz
```

Each file contains:

| Key | Shape | Description |
|-----|-------|-------------|
| `mfcc` | `(N, frames, mel_bands)` | Log-Mel spectrogram segments |
| `labels` | `(N,)` | Integer genre label per segment |
| `track_ids` | `(N,)` | Source track ID per segment |
| `mapping` | `(8,)` | Genre index-to-name mapping |

Since each track produces 10 segments, `N ≈ tracks_in_split × 10`.

---

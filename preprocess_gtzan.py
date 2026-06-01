"""
preprocess_gtzan.py – Preprocess the GTZAN dataset for the SingleCNN pipeline.

This script reads raw WAV files from the GTZAN `genres_original/` folder,
computes 128-band log-mel spectrograms, slices each 30-second track into
10 × 3-second segments, performs a stratified 70/15/15 train/val/test split,
and saves the result as three NPZ files that are fully compatible with the
existing FMADataset loader in utils/utils.py.

Dataset structure expected
──────────────────────────
    <source_dir>/
        genres_original/
            blues/
                blues.00000.wav
                blues.00001.wav
                ...
            classical/
            country/
            disco/
            hiphop/
            jazz/
            metal/
            pop/
            reggae/
            rock/

Output (written to <output_dir>/)
──────────────────────────────────
    fma_mel_training.npz      (kept the "fma_mel_" prefix for pipeline compat)
    fma_mel_validation.npz
    fma_mel_test.npz

Each NPZ contains:
    mfcc      – (N, T, 128)  float32   log-mel spectrogram segments
    labels    – (N,)         int64     integer genre labels
    track_ids – (N,)         int64     index of originating track
    mapping   – (G,)         str       sorted genre names

Usage
─────
    python preprocess_gtzan.py --source_dir "C:/Users/nmont/Downloads/Data" --output_dir ./data_gtzan
    python preprocess_gtzan.py --source_dir "C:/Users/nmont/Downloads/Data" --output_dir ./data_gtzan --n_mels 128 --n_segments 10
"""

import os
import argparse
import warnings
import numpy as np
import librosa
from tqdm import tqdm
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# Audio constants
# ──────────────────────────────────────────────
SAMPLE_RATE = 22050
DURATION = 30                                   # seconds per track
SAMPLES_PER_TRACK = SAMPLE_RATE * DURATION


def extract_mel_segments(audio_path, sr=SAMPLE_RATE, n_segments=10,
                         n_mels=128, n_fft=2048, hop_length=512):
    """
    Load a WAV file, pad/crop to exactly `DURATION` seconds, split into
    `n_segments` equal parts, and compute a log-mel spectrogram for each.

    Returns
    -------
    segments : list[np.ndarray]   each of shape (T, n_mels)
    """
    samples_per_segment = int(SAMPLES_PER_TRACK / n_segments)

    try:
        signal, _ = librosa.load(audio_path, sr=sr, mono=True)
    except Exception as e:
        print(f"  [!] Could not load {audio_path}: {e}")
        return None

    # Pad or crop to exactly DURATION seconds
    if len(signal) < SAMPLES_PER_TRACK:
        signal = np.pad(signal, (0, SAMPLES_PER_TRACK - len(signal)),
                        mode='constant')
    else:
        signal = signal[:SAMPLES_PER_TRACK]

    segments = []
    for s in range(n_segments):
        start = samples_per_segment * s
        end = start + samples_per_segment
        segment = signal[start:end]

        mel_spec = librosa.feature.melspectrogram(
            y=segment, sr=sr,
            n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
        )
        log_mel = librosa.power_to_db(mel_spec, ref=np.max)   # (n_mels, T)
        log_mel = log_mel.T                                     # → (T, n_mels)
        segments.append(log_mel)

    return segments


def main():
    parser = argparse.ArgumentParser(
        description="Preprocess the GTZAN dataset into mel-spectrogram NPZ files "
                    "compatible with the existing SingleCNN pipeline.")
    parser.add_argument("--source_dir", type=str, required=True,
                        help="Root of the GTZAN dataset (contains genres_original/)")
    parser.add_argument("--output_dir", type=str, default="./data",
                        help="Where to write the NPZ files (default: ./data)")
    parser.add_argument("--n_mels", type=int, default=128,
                        help="Number of Mel bands (default: 128)")
    parser.add_argument("--n_fft", type=int, default=2048,
                        help="FFT window size (default: 2048)")
    parser.add_argument("--hop_length", type=int, default=512,
                        help="Hop length in samples (default: 512)")
    parser.add_argument("--n_segments", type=int, default=10,
                        help="Number of 3-sec segments per track (default: 10)")
    parser.add_argument("--test_size", type=float, default=0.15,
                        help="Fraction of data for the test split (default: 0.15)")
    parser.add_argument("--val_size", type=float, default=0.15,
                        help="Fraction of data for the validation split (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible splits (default: 42)")
    args = parser.parse_args()

    genres_dir = os.path.join(args.source_dir, "genres_original")
    if not os.path.isdir(genres_dir):
        raise FileNotFoundError(
            f"Expected a 'genres_original' folder inside {args.source_dir}")

    # ── Discover genres ──────────────────────────────────────────────
    genres = sorted([
        d for d in os.listdir(genres_dir)
        if os.path.isdir(os.path.join(genres_dir, d))
    ])
    genre_to_idx = {g: i for i, g in enumerate(genres)}
    print(f"Found {len(genres)} genres: {genres}")

    # ── Collect file paths ───────────────────────────────────────────
    file_paths = []   # (path, genre_idx, track_number)
    track_genres = [] # genre_idx per track (for stratified split)

    track_counter = 0
    for genre in genres:
        genre_path = os.path.join(genres_dir, genre)
        wavs = sorted([
            f for f in os.listdir(genre_path)
            if f.lower().endswith(".wav")
        ])
        for wav_name in wavs:
            full_path = os.path.join(genre_path, wav_name)
            file_paths.append((full_path, genre_to_idx[genre], track_counter))
            track_genres.append(genre_to_idx[genre])
            track_counter += 1

    print(f"Total WAV files: {len(file_paths)}")

    # ── Stratified train / val / test split (at the track level) ─────
    indices = np.arange(len(file_paths))
    track_genres = np.array(track_genres)

    # First split: train+val vs. test
    idx_trainval, idx_test = train_test_split(
        indices, test_size=args.test_size,
        stratify=track_genres, random_state=args.seed,
    )

    # Second split: train vs. val  (relative fraction of remaining data)
    relative_val = args.val_size / (1.0 - args.test_size)
    idx_train, idx_val = train_test_split(
        idx_trainval, test_size=relative_val,
        stratify=track_genres[idx_trainval], random_state=args.seed,
    )

    splits = {
        "training":   idx_train,
        "validation": idx_val,
        "test":       idx_test,
    }

    for name, idxs in splits.items():
        print(f"  {name:12s}: {len(idxs)} tracks  ->  ~{len(idxs) * args.n_segments} segments")

    # ── Extract mel spectrograms ─────────────────────────────────────
    # We process all files and tag each with its split
    print("\nExtracting mel spectrograms ...")

    split_data = {s: {"x": [], "y": [], "ids": []} for s in splits}

    for split_name, idxs in splits.items():
        desc = f"Processing {split_name}"
        for i in tqdm(idxs, desc=desc):
            path, label, track_num = file_paths[i]
            segments = extract_mel_segments(
                path, sr=SAMPLE_RATE, n_segments=args.n_segments,
                n_mels=args.n_mels, n_fft=args.n_fft,
                hop_length=args.hop_length,
            )
            if segments is None:
                continue
            for seg in segments:
                split_data[split_name]["x"].append(seg)
                split_data[split_name]["y"].append(label)
                split_data[split_name]["ids"].append(track_num)

    # ── Save NPZ files ──────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)

    for split_name, data in split_data.items():
        if len(data["x"]) == 0:
            print(f"[!] No data for split '{split_name}' -- skipping.")
            continue

        x = np.array(data["x"], dtype=np.float32)
        y = np.array(data["y"], dtype=np.int64)
        ids = np.array(data["ids"], dtype=np.int64)

        out_path = os.path.join(args.output_dir, f"fma_mel_{split_name}.npz")
        np.savez_compressed(out_path, mfcc=x, labels=y,
                            track_ids=ids, mapping=np.array(genres))

        print(f"  [OK] Saved {out_path}  --  shape {x.shape}, "
              f"{len(np.unique(y))} classes, {len(x)} segments")

    # ── Summary ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  GTZAN Preprocessing Complete")
    print("=" * 60)
    print(f"  Output directory : {os.path.abspath(args.output_dir)}")
    print(f"  Genres ({len(genres)})      : {genres}")
    print(f"  Mel bands        : {args.n_mels}")
    print(f"  Segments/track   : {args.n_segments}")
    print(f"  Split            : train {1 - args.test_size - args.val_size:.0%} / "
          f"val {args.val_size:.0%} / test {args.test_size:.0%}")
    print("=" * 60)
    print(f"\nTo train, run:")
    print(f"  python main.py --data_dir {args.output_dir}")


if __name__ == "__main__":
    main()

import os
import argparse
import ast
import warnings
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
from multiprocessing import Pool, cpu_count

warnings.filterwarnings("ignore")

SAMPLE_RATE = 22050
DURATION = 30  
SAMPLES_PER_TRACK = SAMPLE_RATE * DURATION
NUM_SEGMENTS = 10
SAMPLES_PER_SEGMENT = int(SAMPLES_PER_TRACK / NUM_SEGMENTS) # 3 seconds each

def load_fma_tracks(metadata_dir):
    """Load FMA tracks metadata"""
    filepath = os.path.join(metadata_dir, 'tracks.csv')
    tracks = pd.read_csv(filepath, index_col=0, header=[0, 1])
    
    if ('set', 'subset') in tracks.columns:
        tracks[('set', 'subset')] = tracks[('set', 'subset')].astype('category')
    if ('set', 'split') in tracks.columns:
        tracks[('set', 'split')] = tracks[('set', 'split')].astype('category')
    if ('track', 'genre_top') in tracks.columns:
        tracks[('track', 'genre_top')] = tracks[('track', 'genre_top')].astype('category')
        
    return tracks

def get_audio_path(audio_dir, track_id):
    """Return the absolute path of the track MP3 file"""
    tid_str = f"{track_id:06d}"
    return os.path.join(audio_dir, tid_str[:3], f"{tid_str}.mp3")

def process_single_track(args):
    """
    Skips already-processed tracks (cache hit) to support resuming interrupted runs
   - Loads the MP3 with librosa, resampled to 22,050 Hz mono
   - Pads or crops the signal to exactly 30 seconds
   - Splits the signal into 10 segments of 3 seconds each
   - For each segment, computes a Log-Mel spectrogram
   - Saves all 10 segments to a .npz cache file per track
    """
    track_id, audio_path, label, split, n_mels, n_fft, hop_length, cache_dir = args
    
    cache_path = os.path.join(cache_dir, f"{track_id:06d}.npz")
    if os.path.exists(cache_path):
        return {
            'track_id': track_id,
            'label': label,
            'split': split,
            'success': True
        }
        
    if not os.path.exists(audio_path):
        return None
        
    try:
        signal, sr = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
        
        if len(signal) < SAMPLES_PER_TRACK:
            signal = np.pad(signal, (0, SAMPLES_PER_TRACK - len(signal)), mode='constant')
        else:
            signal = signal[:SAMPLES_PER_TRACK]
            
        track_segments = []
        
        for s in range(NUM_SEGMENTS):
            start = SAMPLES_PER_SEGMENT * s
            end = start + SAMPLES_PER_SEGMENT
            segment = signal[start:end]
            
            # Mel-spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=segment,
                sr=sr,
                n_fft=n_fft,
                hop_length=hop_length,
                n_mels=n_mels
            )
            
            # Convert to Log-Mel scale
            log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
            
            log_mel_spec = log_mel_spec.T
            track_segments.append(log_mel_spec.tolist())
            
        # Ensure cache directory exists
        os.makedirs(cache_dir, exist_ok=True)
        cache_path = os.path.join(cache_dir, f"{track_id:06d}.npz")
        np.savez_compressed(cache_path, segments=np.array(track_segments, dtype=np.float32), label=label, split=split)
        
        return {
            'track_id': track_id,
            'label': label,
            'split': split,
            'success': True
        }
    except Exception as e:
        # Some MP3 files might be corrupted
        print(f"Error processing track {track_id} ({audio_path}): {e}")
        return {
            'track_id': track_id,
            'success': False
        }

def main():
    parser = argparse.ArgumentParser(description="Preprocess FMA small dataset and extract Mel-spectrograms")
    parser.add_argument('--data_dir', type=str, default='./data', help='Path to data directory')
    parser.add_argument('--n_mels', type=int, default=128, help='Number of Mel bands')
    parser.add_argument('--n_fft', type=int, default=2048, help='FFT window size')
    parser.add_argument('--hop_length', type=int, default=512, help='Hop length in samples')
    parser.add_argument('--limit', type=int, default=0, help='Max tracks to process (0 for all)')
    parser.add_argument('--num_workers', type=int, default=0, help='Number of parallel workers (0 for CPU count)')
    args = parser.parse_args()
    
    metadata_dir = os.path.join(args.data_dir, 'fma_metadata')
    audio_dir = os.path.join(args.data_dir, 'fma_small')
    cache_dir = os.path.join(args.data_dir, 'fma_cache')
    
    tracks = load_fma_tracks(metadata_dir)
    
    # Filter for FMA-small subset
    print("Filtering tracks for 'small' subset...")
    small_tracks = tracks[tracks[('set', 'subset')] == 'small']
    
    # Remove tracks with missing genres
    small_tracks = small_tracks.dropna(subset=[('track', 'genre_top')])
    
    # Clean up categories so we only keep the 8 genres actually present in the FMA-small subset
    small_tracks[('track', 'genre_top')] = small_tracks[('track', 'genre_top')].cat.remove_unused_categories()
    
    # Create genre label mappings
    genres = small_tracks[('track', 'genre_top')].cat.categories.tolist()
    genre_to_idx = {genre: i for i, genre in enumerate(genres)}
    print(f"Detected {len(genres)} genres: {genres}")
    
    # Keep track of indices
    track_list = []
    for track_id, row in small_tracks.iterrows():
        genre = row[('track', 'genre_top')]
        split = row[('set', 'split')]
        audio_path = get_audio_path(audio_dir, track_id)
        label_idx = genre_to_idx[genre]
        track_list.append((track_id, audio_path, label_idx, split))
        
    print(f"Total potential FMA-small tracks with labels: {len(track_list)}")
    
    # Shuffle or limit if requested
    if args.limit > 0:
        np.random.seed(42)
        indices = np.random.choice(len(track_list), min(args.limit, len(track_list)), replace=False)
        track_list = [track_list[i] for i in indices]
        print(f"Limiting preprocessing to {len(track_list)} tracks.")
        
    # Prepare arguments for multiprocessing pool
    os.makedirs(cache_dir, exist_ok=True)
    pool_args = [
        (tid, path, lbl, splt, args.n_mels, args.n_fft, args.hop_length, cache_dir)
        for tid, path, lbl, splt in track_list
    ]
    
    workers = args.num_workers if args.num_workers > 0 else cpu_count()
    print(f"Starting parallel preprocessing with {workers} workers...")
    
    results = []
    with Pool(workers) as p:
        # Use tqdm to show extraction progress
        for res in tqdm(p.imap_unordered(process_single_track, pool_args), total=len(pool_args)):
            if res is not None and res.get('success', False):
                results.append(res)
                
    print(f"Successfully preprocessed {len(results)} out of {len(track_list)} files.")
    
    # Organize by split
    splits = {
        'training': [],
        'validation': [],
        'test': []
    }
    
    for item in results:
        split = item['split']
        if split not in splits:
            split = 'training'  # fallback
        splits[split].append(item)
            
    # Save datasets
    output_dir = args.data_dir
    os.makedirs(output_dir, exist_ok=True)
    
    for split_name, metadata_list in splits.items():
        print(f"Aggregating {split_name} split ({len(metadata_list)} tracks)...")
        x_list = []
        y_list = []
        ids_list = []
        
        for item in tqdm(metadata_list, desc=f"Loading {split_name} cache"):
            track_id = item['track_id']
            cache_path = os.path.join(cache_dir, f"{track_id:06d}.npz")
            if os.path.exists(cache_path):
                try:
                    cache_data = np.load(cache_path)
                    segments = cache_data['segments']
                    label = int(cache_data['label'])
                    
                    for segment in segments:
                        x_list.append(segment)
                        y_list.append(label)
                        ids_list.append(track_id)
                except Exception as e:
                    print(f"Error loading cache for track {track_id}: {e}")
                    
        if len(x_list) == 0:
            print(f"WARNING: No tracks found for split {split_name}")
            continue
            
        x = np.array(x_list, dtype=np.float32)
        y = np.array(y_list, dtype=np.int64)
        ids = np.array(ids_list, dtype=np.int64)
        
        print(f"Split {split_name}: inputs shape = {x.shape}, targets shape = {y.shape}")
        
        output_file = os.path.join(output_dir, f"fma_mel_{split_name}.npz")
        np.savez_compressed(output_file, mfcc=x, labels=y, track_ids=ids, mapping=genres)
        print(f"Saved preprocessed data to {output_file}")
        
    # Clean up cache files
    print("Cleaning up temporary cache files...")
    import shutil
    try:
        shutil.rmtree(cache_dir)
        print("Temporary cache folder deleted successfully.")
    except Exception as e:
        print(f"Error deleting cache folder {cache_dir}: {e}")
        
    print("Preprocessing completed successfully!")

if __name__ == "__main__":
    main()

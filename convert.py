import os
import argparse
import soundfile as sf
import librosa
import numpy as np
from tqdm import tqdm

def convert_file(input_path, output_path, target_sr=16000):
    audio, sr = sf.read(input_path, always_2d=False)
    # Convert to mono if stereo
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    # Resample to target sample rate
    if sr != target_sr:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr, res_type='kaiser_best')
    # Save
    sf.write(output_path, audio, target_sr)
    return True

def main():
    parser = argparse.ArgumentParser(description='Convert audio files to 16kHz mono.')
    parser.add_argument('input_dir', help='Directory containing input WAV files')
    parser.add_argument('--output_dir', help='Directory to save converted files (default: same as input, overwrites)')
    parser.add_argument('--ext', default='.wav', help='File extension (default: .wav)')
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir if args.output_dir else input_dir
    os.makedirs(output_dir, exist_ok=True)

    files = [f for f in os.listdir(input_dir) if f.endswith(args.ext)]
    if not files:
        print(f"No {args.ext} files found in {input_dir}")
        return

    print(f"Converting {len(files)} files to 16kHz mono...")
    for fname in tqdm(files):
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)
        convert_file(in_path, out_path)

    print("Done.")

if __name__ == '__main__':
    main()
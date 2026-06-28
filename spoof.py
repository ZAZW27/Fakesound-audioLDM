import setuptools
import os
import json
import random
import tempfile
import soundfile as sf
import numpy as np
import torch
import audioldm

# ---------- CONFIG ----------
RAW_DIR = "./datasets/zeroshot"
FAKE_DIR = "./datasets/fake/zeroshot"
CAPTION = "a person is giving a speech"
SR = 16000
SEGMENT_DURATION = 10.0
LENGTH_RANGE = (0.5, 9.5)
MODEL_NAME = "audioldm-s-full"  
USE_CPU = False                 
# ----------------------------

def load_model():
    print(f"Loading AudioLDM1 model: {MODEL_NAME} ...")
    model = audioldm.build_model(model_name=MODEL_NAME)
    if not USE_CPU:
        model = model.to("cuda")
        print("Model on GPU (float32).")
    else:
        model = model.to("cpu")
        print("Model on CPU (RAM). This will be slow.")
    return model
def extract_audio_from_result(result):
    if isinstance(result, (list, tuple)):
        result = result[0]
    if not isinstance(result, np.ndarray):
        result = np.array(result)
    if hasattr(result, 'cpu'):
        result = result.cpu().numpy()

    result = np.squeeze(result)

    if result.ndim == 2:
        if result.shape[0] <= 2 and result.shape[1] > result.shape[0]:
            result = result.T             
        if result.shape[1] > 1:
            result = result.mean(axis=1)  
        else:
            result = result[:, 0]
    elif result.ndim > 2:
        result = result.reshape(-1)

    result = result.astype(np.float32)
    target_len = int(SR * SEGMENT_DURATION)
    if len(result) < target_len:
        result = np.pad(result, (0, target_len - len(result)))
    else:
        result = result[:target_len]
    return result

def process_one(model, raw_path, base_name):
    audio, sr = sf.read(raw_path, always_2d=False)
    if len(audio) != SR * SEGMENT_DURATION:
        print(f"Warning! {base_name}: length {len(audio)} != 160000, skipping")
        return None

    low, high = LENGTH_RANGE
    seg_len = round(random.uniform(low, min(high, 9.8)), 3)
    max_start = SEGMENT_DURATION - seg_len
    start = round(random.uniform(0.0, max_start), 3)
    end = round(start + seg_len, 3)
    start_ratio = start / SEGMENT_DURATION
    end_ratio = end / SEGMENT_DURATION

    onset_str = f"{start}_{end}"
    fake_name = f"{base_name}_{onset_str}.wav"
    fake_path = os.path.join(FAKE_DIR, fake_name)
    if os.path.exists(fake_path):
        print(f"⏭{fake_name} already exists, skipping.")
        return {"base": base_name, "fake": fake_path, "genuine": os.path.join(FAKE_DIR, f"{base_name}.wav"), "onset": onset_str}

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
        sf.write(tmp_path, audio, SR)

    try:
        print(f"Generating {base_name} ({seg_len}s from {start}s to {end}s)")
        raw_result = audioldm.super_resolution_and_inpainting(
            latent_diffusion=model,
            text=CAPTION,
            original_audio_file_path=tmp_path,
            seed=random.randint(0, 99999),
            ddim_steps=50,
            duration=SEGMENT_DURATION,
            batchsize=1,
            guidance_scale=3.5,
            n_candidate_gen_per_text=1,
            time_mask_ratio_start_and_end=(start_ratio, end_ratio)
        )
        result = extract_audio_from_result(raw_result)
    finally:
        os.remove(tmp_path)

    os.makedirs(FAKE_DIR, exist_ok=True)
    sf.write(fake_path, result, SR)

    genuine_path = os.path.join(FAKE_DIR, f"{base_name}.wav")
    if not os.path.exists(genuine_path):
        sf.write(genuine_path, audio, SR)

    if not USE_CPU:
        torch.cuda.empty_cache()

    return {"base": base_name, "fake": fake_path, "genuine": genuine_path, "onset": onset_str}

def main():
    os.makedirs(FAKE_DIR, exist_ok=True)
    model = load_model()

    raw_files = [f for f in os.listdir(RAW_DIR) if f.endswith(".wav")]
    print(f"Found {len(raw_files)} raw zeroshot files.")

    json_path = "zeroshot.json"
    if os.path.exists(json_path):
        with open(json_path, 'r') as f:
            records = json.load(f).get("audios", [])
    else:
        records = []

    existing_bases = {r["original_file"].replace(".wav", "") for r in records if r["label"] == 0}

    for fname in raw_files:
        base = os.path.splitext(fname)[0]
        if base in existing_bases:
            print(f"⏭{base} already in JSON, skipping.")
            continue
        raw_path = os.path.join(RAW_DIR, fname)
        info = process_one(model, raw_path, base)
        if info is None:
            continue
        records.append({
            "audio_id": f"{base}_{info['onset']}",
            "label": 1,
            "onset_offset": info["onset"],
            "filepath": info["fake"],
            "caption": CAPTION,
            "original_file": f"{base}.wav"
        })
        records.append({
            "audio_id": base,
            "label": 0,
            "onset_offset": "0_0",
            "filepath": info["genuine"],
            "caption": CAPTION,
            "original_file": f"{base}.wav"
        })
        existing_bases.add(base)

        with open(json_path, "w") as f:
            json.dump({"audios": records}, f, indent=2)

    print(f"Done. Generated {len(records)//2} fake+genuine pairs.")
    print(f"JSON saved to {json_path}")
    print(f"Audio saved to {FAKE_DIR}")

if __name__ == "__main__":
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    main()
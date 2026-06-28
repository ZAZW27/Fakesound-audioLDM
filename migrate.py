import os
import json
from collections import defaultdict

# ---------- CONFIG ----------
# Set this to True to actually write changes. False = dry run (read-only).
WRITE_MODE = True  # <--- CHANGE TO True WHEN READY

# Paths
NEW_ZEROSHOT_JSON = "./zeroshot.json"
TRAIN_JSON = "/mnt/storage/Documents/kuliah/matkul/semester 4/ml/TUBES/FakeSound_test/deepfake_data/train.json"
TEST_ZEROSHOT_JSON = "/mnt/storage/Documents/kuliah/matkul/semester 4/ml/TUBES/FakeSound_test/deepfake_data/test_zeroshot.json"

# Where the new fake audio files will be located (after migration)
# Update this to match where the new files will be placed
NEW_AUDIO_BASE = "fake/zeroshot"  # relative path inside FakeSound_test
# ----------------------------

def get_base_from_audio_id(audio_id):
    """Extract base name from audio_id. 
    Example: 'Recording (1)_part_003_0.094_6.349' -> 'Recording (1)_part_003'
    """
    parts = audio_id.split('_')
    if len(parts) >= 3:
        # Last two parts are onset and offset (floats)
        return '_'.join(parts[:-2])
    return audio_id

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def save_json(data, path):
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)

def main():
    print("=" * 70)
    print("ZEROSHOT METADATA UPDATE SCRIPT")
    print(f"Mode: {'DRY RUN (read-only)' if not WRITE_MODE else 'WRITE MODE (will modify files)'}")
    print("=" * 70)

    # 1. Load new zeroshot.json
    print("\n[1] Loading new zeroshot.json...")
    if not os.path.exists(NEW_ZEROSHOT_JSON):
        print(f"❌ {NEW_ZEROSHOT_JSON} not found. Exiting.")
        return
    new_data = load_json(NEW_ZEROSHOT_JSON)
    new_entries = new_data.get("audios", [])
    print(f"    Found {len(new_entries)} entries in new zeroshot.json")

    # 2. Build mapping: base_name -> fake info
    base_to_fake = {}
    for entry in new_entries:
        if entry.get("label") == 1:  # fake entries only
            base = get_base_from_audio_id(entry["audio_id"])
            base_to_fake[base] = {
                "onset_offset": entry["onset_offset"],
                "filepath": entry["filepath"],  # original filepath from new JSON
                "audio_id": entry["audio_id"],
                "caption": entry.get("caption", "a person is giving a speech"),
                "original_file": entry.get("original_file", f"{base}.wav")
            }
    print(f"    Found {len(base_to_fake)} fake entries in new zeroshot.json")

    # 3. Load existing JSONs
    print("\n[2] Loading existing JSONs...")
    train_data = load_json(TRAIN_JSON) if os.path.exists(TRAIN_JSON) else {"audios": []}
    test_zeroshot_data = load_json(TEST_ZEROSHOT_JSON) if os.path.exists(TEST_ZEROSHOT_JSON) else {"audios": []}
    print(f"    train.json: {len(train_data.get('audios', []))} entries")
    print(f"    test_zeroshot.json: {len(test_zeroshot_data.get('audios', []))} entries")

    # 4. For each base in new data, find and update fake entries in train and test_zeroshot
    print("\n[3] Scanning for matching fake entries to update:")
    updates = []
    additions = []
    not_found = []

    for base, new_info in base_to_fake.items():
        new_onset = new_info["onset_offset"]
        # Construct new filepath using the same filename pattern as new JSON
        # But we'll place it in the target directory: fake/zeroshot/
        new_filename = f"{base}_{new_onset}.wav"
        new_filepath = f"{NEW_AUDIO_BASE}/{new_filename}"
        
        updated = False
        
        # Check in train.json
        for entry in train_data.get("audios", []):
            entry_base = get_base_from_audio_id(entry["audio_id"])
            if entry_base == base and entry.get("label") == 1:
                old_onset = entry.get("onset_offset")
                old_fp = entry.get("filepath")
                updates.append({
                    "file": "train.json",
                    "base": base,
                    "old_onset": old_onset,
                    "new_onset": new_onset,
                    "old_filepath": old_fp,
                    "new_filepath": new_filepath
                })
                if WRITE_MODE:
                    entry["onset_offset"] = new_onset
                    entry["filepath"] = new_filepath
                    entry["audio_id"] = f"{base}_{new_onset}"
                updated = True
                break
        
        # If not in train, check test_zeroshot.json
        if not updated:
            for entry in test_zeroshot_data.get("audios", []):
                entry_base = get_base_from_audio_id(entry["audio_id"])
                if entry_base == base and entry.get("label") == 1:
                    old_onset = entry.get("onset_offset")
                    old_fp = entry.get("filepath")
                    updates.append({
                        "file": "test_zeroshot.json",
                        "base": base,
                        "old_onset": old_onset,
                        "new_onset": new_onset,
                        "old_filepath": old_fp,
                        "new_filepath": new_filepath
                    })
                    if WRITE_MODE:
                        entry["onset_offset"] = new_onset
                        entry["filepath"] = new_filepath
                        entry["audio_id"] = f"{base}_{new_onset}"
                    updated = True
                    break
        
        if not updated:
            not_found.append(base)
            # Optionally add new entry if not found
            # For now, we'll just list them
            pass

    # 5. Show updates
    print(f"\n    Found {len(updates)} entries to update")
    for u in updates:
        print(f"    📝 {u['file']}: {u['base']}")
        print(f"        onset: {u['old_onset']} -> {u['new_onset']}")
        print(f"        file: {os.path.basename(u['old_filepath'])} -> {os.path.basename(u['new_filepath'])}")

    if not_found:
        print(f"\n    ⚠️ {len(not_found)} bases not found in train.json or test_zeroshot.json:")
        for base in not_found[:10]:
            print(f"        - {base}")
        if len(not_found) > 10:
            print(f"        ... and {len(not_found)-10} more")

    # 6. Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Entries to update: {len(updates)}")
    print(f"Entries not found: {len(not_found)}")

    if WRITE_MODE:
        # Save updated JSONs
        print("\n[4] Saving JSONs...")
        save_json(train_data, TRAIN_JSON)
        save_json(test_zeroshot_data, TEST_ZEROSHOT_JSON)
        print(f"    ✅ Saved {TRAIN_JSON}")
        print(f"    ✅ Saved {TEST_ZEROSHOT_JSON}")
        print("\n✅ All changes applied.")
    else:
        print("\n🔍 DRY RUN COMPLETE. No changes were made.")
        print("   To apply changes, set WRITE_MODE = True in the script and run again.")

if __name__ == "__main__":
    main()
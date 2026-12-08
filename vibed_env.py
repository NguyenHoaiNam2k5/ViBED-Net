"""
Path / environment configuration for the ViBED-Net notebooks.

The same notebooks run locally (from the repository root) and on Kaggle.

Local layout (unchanged from the original project):
    dataset/DAiSEE/DAiSEE/{DataSet,Labels}         raw DAiSEE
    dataset/daisee-separated/{Train,Validation,Test}/<label>/
    dataset/daisee-separated/Train/<label>/Augmented/
    efficientNet_features/*.pkl
    models/*.pt

Kaggle layout:
    /kaggle/input/...                               raw DAiSEE (auto-detected) and
                                                    outputs of earlier notebooks
    /tmp/daisee-separated/...                       symlinks to the raw videos
                                                    (rebuilt in seconds each session,
                                                    not saved in the notebook output)
    /kaggle/working/augmented/Train/<label>/Augmented/
    /kaggle/working/efficientNet_features/*.pkl
    /kaggle/working/models/*.pt

Set the environment variable DAISEE_ROOT to override the auto-detected folder
that contains "DataSet" and "Labels".
"""
import glob
import os
import shutil
import time

ON_KAGGLE = os.path.isdir("/kaggle/input")

# Kaggle stops a session after 12 hours, and work cut off that way may not reach the
# notebook output. Long notebooks therefore stop on their own when this budget is used
# up, so the version finishes normally and its output (including checkpoints) is saved.
# The clock starts when this module is first imported, i.e. in the setup cell.
SESSION_START = time.time()
TIME_BUDGET_HOURS = float(os.environ.get("VIBED_TIME_BUDGET_HOURS", "11.5"))


def hours_left():
    """Hours left in the time budget of this session."""
    return TIME_BUDGET_HOURS - (time.time() - SESSION_START) / 3600


def out_of_time(margin_hours=0.0):
    return hours_left() <= margin_hours
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
KAGGLE_INPUT = "/kaggle/input"
KAGGLE_WORKING = "/kaggle/working"
VIDEO_EXTS = (".mp4", ".avi")
_MAX_SEARCH_DEPTH = 7


def _search_input(*parts):
    """Find paths under /kaggle/input matching <any dirs>/<parts...>, shallowest first."""
    found = []
    for depth in range(0, _MAX_SEARCH_DEPTH):
        pattern = os.path.join(KAGGLE_INPUT, *(["*"] * depth), *parts)
        found.extend(glob.glob(pattern))
        if found:
            break
    return found


def _find_daisee_root():
    """Folder that contains DataSet/ and Labels/AllLabels.csv."""
    env = os.environ.get("DAISEE_ROOT")
    if env:
        return env
    if ON_KAGGLE:
        hits = _search_input("Labels", "AllLabels.csv")
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
        return None
    return os.path.join(REPO_DIR, "dataset", "DAiSEE", "DAiSEE")


DAISEE_ROOT = _find_daisee_root()

if ON_KAGGLE:
    SEPARATED_DIR = "/tmp/daisee-separated"
    AUGMENTED_WRITE_DIR = os.path.join(KAGGLE_WORKING, "augmented", "Train")
    FEATURES_DIR = os.path.join(KAGGLE_WORKING, "efficientNet_features")
    MODELS_DIR = os.path.join(KAGGLE_WORKING, "models")
else:
    SEPARATED_DIR = os.path.join(REPO_DIR, "dataset", "daisee-separated")
    AUGMENTED_WRITE_DIR = os.path.join(SEPARATED_DIR, "Train")
    FEATURES_DIR = os.path.join(REPO_DIR, "efficientNet_features")
    MODELS_DIR = os.path.join(REPO_DIR, "models")

os.makedirs(FEATURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def _raw_split_dir(split):
    for name in ("DataSet", "Dataset", "dataset"):
        d = os.path.join(DAISEE_ROOT, name, split)
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(f"Cannot find the {split} split under {DAISEE_ROOT}")


def labels_csv():
    if DAISEE_ROOT is None:
        raise FileNotFoundError(
            "DAiSEE not found. On Kaggle, add the DAiSEE dataset with 'Add Input' "
            "(it must contain Labels/AllLabels.csv and DataSet/), or set DAISEE_ROOT."
        )
    return os.path.join(DAISEE_ROOT, "Labels", "AllLabels.csv")


def label_csvs():
    """AllLabels.csv first, then the per-split label files that exist."""
    paths = [labels_csv()]
    for split in ("Train", "Validation", "Test"):
        p = os.path.join(DAISEE_ROOT, "Labels", f"{split}Labels.csv")
        if os.path.isfile(p):
            paths.append(p)
        else:
            print(f"[Note] {p} not found, using the other label files only")
    return paths


def separate_classes(force=False, use_symlinks=None):
    """
    Build SEPARATED_DIR/{split}/{Engagement label}/<video>.
    Uses symlinks on Kaggle (input is read-only and disk is limited),
    copies locally (as the original notebook did).
    """
    import pandas as pd
    from tqdm import tqdm

    if use_symlinks is None:
        use_symlinks = ON_KAGGLE
    marker = os.path.join(SEPARATED_DIR, SEPARATED_MARKER)
    if os.path.exists(marker) and not force:
        print("Separated dataset already exists:", SEPARATED_DIR)
        return

    # DAiSEE ships four label files and none of them is complete:
    # AllLabels.csv misses 143 Test clips (61 of them are in TestLabels.csv), while
    # TrainLabels.csv / ValidationLabels.csv miss clips that AllLabels.csv has.
    # Where two files label the same clip they agree, so take the union.
    label_map, conflicts = {}, []
    for csv_path in label_csvs():
        labels_df = pd.read_csv(csv_path)
        labels_df.columns = [c.strip() for c in labels_df.columns]
        engagement = pd.to_numeric(labels_df["Engagement"], errors="coerce")
        added = 0
        for clip, eng in zip(labels_df["ClipID"].astype(str), engagement):
            if pd.isna(eng):
                continue
            # Match by file name WITHOUT extension: some DAiSEE copies store a clip
            # as .mp4 while the csv lists it as .avi (or the other way round).
            key, lbl = clip_key(clip), str(int(eng))
            if key not in label_map:
                label_map[key] = lbl
                added += 1
            elif label_map[key] != lbl:
                conflicts.append((key, label_map[key], lbl, os.path.basename(csv_path)))
        print(f"{os.path.basename(csv_path)}: {len(labels_df)} rows, {added} clips not in the files read before")
    print(f"Engagement labels for {len(label_map)} clips in total")
    if conflicts:
        print(f"[Warning] {len(conflicts)} clips have different labels in different files "
              f"(the first file read wins), e.g. {conflicts[:3]}")

    seen = {}         # clip -> split, to detect a clip present in several splits
    cross_split = []
    for split in ("Train", "Validation", "Test"):
        destination = os.path.join(SEPARATED_DIR, split)
        os.makedirs(destination, exist_ok=True)
        unlabeled, duplicates, per_class, placed = [], 0, {}, set()
        for dirpath, _, filenames in tqdm(os.walk(_raw_split_dir(split)), desc=split):
            for fname in sorted(filenames):
                if not fname.lower().endswith(VIDEO_EXTS):
                    continue
                key = clip_key(fname)
                if key not in label_map:
                    unlabeled.append(os.path.join(dirpath, fname))
                    continue
                if key in seen and seen[key] != split:
                    cross_split.append((fname, seen[key], split))
                seen.setdefault(key, split)
                lbl = label_map[key]
                dst_dir = os.path.join(destination, lbl)
                os.makedirs(dst_dir, exist_ok=True)
                src_path = os.path.join(dirpath, fname)
                dst_path = os.path.join(dst_dir, fname)
                if dst_path in placed:
                    duplicates += 1
                    continue
                placed.add(dst_path)
                per_class[lbl] = per_class.get(lbl, 0) + 1
                if os.path.lexists(dst_path):   # left over from an older run
                    continue
                if use_symlinks:
                    os.symlink(src_path, dst_path)
                else:
                    shutil.copy2(src_path, dst_path)
        print(f"[{split}] videos per class: {dict(sorted(per_class.items()))}, "
              f"total {sum(per_class.values())}, no label: {len(unlabeled)}, duplicates: {duplicates}")
        if unlabeled:
            with open(os.path.join(SEPARATED_DIR, f"unlabeled_{split}.txt"), "w") as f:
                f.write("\n".join(unlabeled))
            print(f"    first unlabeled files: {[os.path.basename(p) for p in unlabeled[:3]]} "
                  f"(full list in {SEPARATED_DIR}/unlabeled_{split}.txt)")

    if cross_split:
        print(f"[Warning] {len(cross_split)} clips are in more than one split, e.g. {cross_split[:3]}")

    open(marker, "w").close()
    print("Separated dataset ready:", SEPARATED_DIR)


SEPARATED_MARKER = ".done_v3"   # bump when the separation logic changes, so old trees are rebuilt


def clip_key(name):
    """Clip id used to match a video file with the label csvs: base name without extension."""
    return os.path.splitext(os.path.basename(str(name).strip()))[0]


def ensure_separated():
    if not os.path.exists(os.path.join(SEPARATED_DIR, SEPARATED_MARKER)):
        separate_classes()


def augmented_videos(label):
    """Full paths of all augmented videos of a Train class, sorted by file name.
    Collected from AUGMENTED_WRITE_DIR and from every attached Kaggle input, so the
    output of several (resumed) augmentation runs can be used together."""
    label = str(label)
    dirs = [os.path.join(AUGMENTED_WRITE_DIR, label, "Augmented")]
    if ON_KAGGLE:
        dirs += _search_input("augmented", "Train", label, "Augmented")
    found = {}
    for d in dirs:
        if os.path.isdir(d):
            for v in list_videos(d):
                found.setdefault(v, os.path.join(d, v))
    return [found[v] for v in sorted(found)]


def augmented_dir(label):
    """Folder holding the augmented videos for a Train class, or None."""
    label = str(label)
    local = os.path.join(AUGMENTED_WRITE_DIR, label, "Augmented")
    if os.path.isdir(local) and os.listdir(local):
        return local
    if ON_KAGGLE:
        hits = _search_input("augmented", "Train", label, "Augmented")
        if hits:
            return hits[0]
    return None


def list_videos(folder):
    """Video files in a folder, sorted so every extractor sees the same order."""
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(VIDEO_EXTS))


def list_labels(split_dir):
    return sorted((d for d in os.listdir(split_dir) if d.isdigit()), key=int)


_warned_multi = set()


def _pick_input(name, hits):
    """First hit; warn once if several attached inputs contain a file with this name."""
    if len(hits) > 1 and name not in _warned_multi:
        _warned_multi.add(name)
        print(f"[Warning] {name} is in {len(hits)} attached inputs, using {hits[0]}:\n    "
              + "\n    ".join(hits) + "\n    Remove the outdated input if this is the wrong one.")
    return hits[0]


def feature_path(name):
    """Path to a feature/label pickle: FEATURES_DIR first, then any Kaggle input."""
    p = os.path.join(FEATURES_DIR, name)
    if os.path.exists(p):
        return p
    if ON_KAGGLE:
        hits = _search_input(name)
        if hits:
            return _pick_input(name, hits)
    return p


def model_path(name):
    """Path to a model checkpoint: MODELS_DIR first, then any Kaggle input."""
    p = os.path.join(MODELS_DIR, name)
    if os.path.exists(p):
        return p
    if ON_KAGGLE:
        hits = _search_input(name)
        if hits:
            return _pick_input(name, hits)
    return p


def feature_exists(name):
    return os.path.exists(feature_path(name))


def print_env():
    print("ON_KAGGLE        :", ON_KAGGLE)
    print("DAISEE_ROOT      :", DAISEE_ROOT)
    print("SEPARATED_DIR    :", SEPARATED_DIR)
    print("AUGMENTED_WRITE  :", AUGMENTED_WRITE_DIR)
    print("FEATURES_DIR     :", FEATURES_DIR)
    print("MODELS_DIR       :", MODELS_DIR)
    print("TIME_BUDGET      :", f"{TIME_BUDGET_HOURS} h (long notebooks stop on their own after this)")

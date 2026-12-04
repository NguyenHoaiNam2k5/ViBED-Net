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

ON_KAGGLE = os.path.isdir("/kaggle/input")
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
    marker = os.path.join(SEPARATED_DIR, ".done")
    if os.path.exists(marker) and not force:
        print("Separated dataset already exists:", SEPARATED_DIR)
        return

    labels_df = pd.read_csv(labels_csv())
    labels_df.columns = [c.strip() for c in labels_df.columns]
    label_map = dict(zip(labels_df["ClipID"], labels_df["Engagement"].astype(str)))

    for split in ("Train", "Validation", "Test"):
        destination = os.path.join(SEPARATED_DIR, split)
        os.makedirs(destination, exist_ok=True)
        missing = 0
        for dirpath, _, filenames in tqdm(os.walk(_raw_split_dir(split)), desc=split):
            for fname in filenames:
                if not fname.lower().endswith(VIDEO_EXTS):
                    continue
                if fname not in label_map:
                    missing += 1
                    continue
                dst_dir = os.path.join(destination, label_map[fname])
                os.makedirs(dst_dir, exist_ok=True)
                src_path = os.path.join(dirpath, fname)
                dst_path = os.path.join(dst_dir, fname)
                if os.path.lexists(dst_path):
                    continue
                if use_symlinks:
                    os.symlink(src_path, dst_path)
                else:
                    shutil.copy2(src_path, dst_path)
        if missing:
            print(f"[{split}] {missing} videos had no label and were skipped")

    open(marker, "w").close()
    print("Separated dataset ready:", SEPARATED_DIR)


def ensure_separated():
    if not os.path.exists(os.path.join(SEPARATED_DIR, ".done")):
        separate_classes()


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


def feature_path(name):
    """Path to a feature/label pickle: FEATURES_DIR first, then any Kaggle input."""
    p = os.path.join(FEATURES_DIR, name)
    if os.path.exists(p):
        return p
    if ON_KAGGLE:
        hits = _search_input(name)
        if hits:
            return hits[0]
    return p


def model_path(name):
    """Path to a model checkpoint: MODELS_DIR first, then any Kaggle input."""
    p = os.path.join(MODELS_DIR, name)
    if os.path.exists(p):
        return p
    if ON_KAGGLE:
        hits = _search_input(name)
        if hits:
            return hits[0]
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

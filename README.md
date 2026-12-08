# ViBED-Net: Video Based Engagement Detection Network Using Face-Aware and Scene-Aware Spatiotemporal Cues

This repository contains notebooks and scripts used for the ViBED-Net engagement-detection experiments. This README explains the recommended execution order and provides copy-paste commands to run the pipeline on macOS (zsh). Run everything from the repository root.

## High-level run order

1. `daisee-seperate-classes.ipynb` — split / reorganize dataset into separate classes (preprocessing)
2. `daisee-augmentation.ipynb` — dataset augmentation (generate augmented images/records)
3. Feature extraction notebooks — extract features from images/videos
   - `daisee-efficient-net-v2-feature-extractor.ipynb` — main feature extractor
   - `daisee-efficient-net-v2-feature-extractor-face.ipynb` — face-specific feature extractor (optional)
4. Training & evaluation notebooks/scripts — train and evaluate models
   - `daisee-efficient-net-lstm.ipynb` — EfficientNet + LSTM training/eval
   - `daisee-efficient-net-transformer.ipynb` — EfficientNet + Transformer training/eval

> There are other notebooks in the repo (for example `data_preprocess.ipynb`) that may be useful for inspecting or preparing data; the list above is the recommended pipeline order.

## Running on Kaggle

Every pipeline notebook starts with a setup cell. On Kaggle it clones this repository to `/tmp/ViBED-Net` and imports [`vibed_env.py`](vibed_env.py), which finds the dataset and sets every path. You do not need to edit any paths.

1. **Notebook settings:** turn on *Accelerator → GPU T4 x2* (or P100) and turn on *Internet*. Internet is needed to clone the repo, `pip install vidaug` and download the EfficientNet weights.
2. **Dataset:** use *Add Input* to attach a DAiSEE dataset. It must contain `Labels/AllLabels.csv` and `DataSet/{Train,Validation,Test}` at any depth; the folder is found automatically. If auto-detection fails, set `os.environ["DAISEE_ROOT"]` before the setup cell.
3. **Import a notebook:** use *File → Import Notebook → GitHub* and paste the link of the notebook you want to run. Then use *Save Version → Save & Run All*.

Where files go on Kaggle:

| What | Path | Saved in the notebook output? |
|---|---|---|
| Videos sorted by label (symlinks to `/kaggle/input`) | `/tmp/daisee-separated` | no. It is rebuilt automatically in seconds |
| Augmented videos | `/kaggle/working/augmented/Train/<label>/Augmented` | yes |
| Features / labels (`*.pkl`) | `/kaggle/working/efficientNet_features` | yes |
| Model checkpoints | `/kaggle/working/models` | yes |

A Kaggle session lasts at most 12 hours, so run the pipeline as separate notebooks and pass results through datasets. After each notebook finishes, use *Output → New Dataset* and attach that dataset as an input to the next notebook. Outputs from earlier steps are found automatically in `/kaggle/input`.

1. `daisee-augmentation.ipynb`: separates the classes itself, then writes the augmented Train videos (`AUG_PER_VIDEO`, default 15 copies per class-0 video and 3 per class-1 video).
   - Runs on CPU only, so set *Accelerator → None*. Videos are processed in parallel on all CPU cores.
   - Copies that already exist, in the working dir or in an attached input, are skipped. If the run times out, attach its output and run it again; the outputs of all runs are used together.
   - Each copy is seeded, so a rerun produces the same videos.
   - Running `daisee-seperate-classes.ipynb` first is optional.
2. `daisee-efficient-net-v2-feature-extractor.ipynb` and `daisee-efficient-net-v2-feature-extractor-face.ipynb`: attach DAiSEE plus every augmentation output. You can run them in parallel as two Kaggle notebooks.
   - Progress is checkpointed every 200 videos. A notebook that times out can be resumed by attaching its partial output.
   - Besides features and labels, each split writes `daisee_<split>_video_names*.pkl`, which says which video every row comes from.
   - If you get CUDA out-of-memory, lower `FRAME_CHUNK`.
3. `daisee-efficient-net-lstm.ipynb` / `daisee-efficient-net-transformer.ipynb`: attach only the outputs of the two extractors. The raw videos are not needed.
   - They check that the full-frame and face features come from the same videos, in the same order.
   - Set `USE_AUGMENTED = False` to train on the original videos only.

**12-hour sessions.** Augmentation, both feature extractors and inference stop on their own when the session reaches `TIME_BUDGET_HOURS` (11.5 h by default, set in `vibed_env.py` or with the environment variable `VIBED_TIME_BUDGET_HOURS`). They print `[stop] ...` instead of being killed, so the version finishes normally and its output, including every checkpoint, is saved. To continue, create a dataset from that output, attach it and run the notebook again; finished work is skipped. The training notebooks take one to two hours and do not need this.

Engagement labels are the union of `AllLabels.csv`, `TrainLabels.csv`, `ValidationLabels.csv` and `TestLabels.csv`: no single file is complete (`AllLabels.csv` lacks 143 Test clips, 61 of which are labeled in `TestLabels.csv`), and where files overlap they agree. With the full DAiSEE this gives 5481 / 1720 / 1784 Train / Validation / Test videos; 82 Test clips have no label anywhere and are skipped. Labels are matched to video files by clip id without the extension, so a clip stored as `.mp4` while a csv lists it as `.avi` is still used. If a finished feature file or checkpoint part was made from a different video list (e.g. an old 1723-video Test set), the extractor notebooks extract it again instead of reusing it. The separation step prints the videos per class for every split and writes any unlabeled files to `unlabeled_<split>.txt`.
4. `daisee-inference.ipynb`: predicts the engagement level of new videos. Attach the output of the training notebook (it contains `models/*.pt`) and your videos. Set `MODEL_TYPE` and `VIDEO_PATHS` in the configuration cell. If `VIDEO_PATHS` is empty, it runs on a few DAiSEE Test videos and shows their true labels next to the predictions.

Do **not** run `pip install -r requirements.txt` on Kaggle. That file was exported from a macOS environment and would replace Kaggle's preinstalled PyTorch/CUDA. The only extra package needed is `vidaug`, which the augmentation notebook installs.

## Prerequisites

- Python 3.8+ (adjust if your environment requires a different version)
- macOS (instructions use zsh)
- Git
- (Optional) GPU + CUDA for Linux. On macOS you may need CPU or Apple Metal (MPS) support — check the notebook's framework (PyTorch/TensorFlow) and install the appropriate binaries.

## Recommended setup (venv + pip)

From the repository root:

```bash
# create & activate virtual env
python3 -m venv .venv
source .venv/bin/activate

# install dependencies (repository provides requirements.txt)
pip install --upgrade pip
pip install -r requirements.txt

# optional helpers for running notebooks non-interactively
pip install papermill nbconvert
```

If you prefer conda, create a conda env and install packages accordingly.

## Notes and troubleshooting

- Always run from the repository root so notebooks that use relative paths find data and modules.
- Inspect the top cells of each notebook for configurable paths (dataset directory, output paths, hyperparameters). Adjust them before executing non-interactively or pass parameters with papermill if supported.
- Timeouts: long-running notebooks may need higher `--ExecutePreprocessor.timeout` values (the examples show 600–3600 seconds). If a cell hangs, try running the notebook interactively to debug.
- Memory / GPU issues: if training runs out of memory, reduce batch size or use a machine with more RAM/GPU memory. On macOS, native CUDA GPUs are not available — use CPU or Apple MPS (if supported by your ML framework) or run on Linux with CUDA.
- Missing dependencies: if you see import errors, install the missing package into the active virtual environment and re-run.
- Checkpointing: training notebooks may save model checkpoints to a `checkpoints/` or `models/` folder. Inspect the notebooks to find the exact paths.


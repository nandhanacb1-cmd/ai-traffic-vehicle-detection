# AI Traffic Vehicle Detection, Tracking and Counting

A Python computer-vision project for detecting objects in traffic images and videos, tracking them across frames, and counting tracked vehicles. It includes a separate night-video pipeline that applies gamma correction and CLAHE before detection.

## Technologies

Python 3.12, Ultralytics YOLO11, OpenCV, NumPy, Supervision ByteTrack and a basic Streamlit upload prototype.

## Implemented functionality

- Image detection with saved bounding-box visualizations.
- Frame-by-frame video detection and annotated MP4 output.
- ByteTrack-based tracking with object IDs.
- Per-class counts for cars, motorcycles, buses and trucks using pretrained COCO class IDs.
- Gamma correction and CLAHE preprocessing for night videos.
- Frame extraction, auto-annotation, label conversion and dataset-splitting utilities.
- Saved configuration, validation metrics and charts from a local YOLO fine-tuning experiment.

The main detection, tracking and counting scripts currently load the pretrained `yolo11n.pt` checkpoint. They do not automatically use the fine-tuned checkpoint.

## Project structure

```text
app.py                       Basic Streamlit upload prototype
detection/                   Image, video and night-video detection
tracking/                    ByteTrack integration
counting/                    Unique-track and per-class counts
utils/                       Brightness, gamma and CLAHE helpers
training/extract_frames.py    Frame-extraction utility
data.yaml                    Local dataset configuration
docs/training-run-5/          Saved local training evidence
requirements.txt             Reduced direct dependency list
docs/requirements-local.txt  Original full environment snapshot
```

## Setup on Windows

Run these commands from the repository root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force -Path uploads, outputs
```

Model binaries and input videos are not stored in this repository. Obtain `yolo11n.pt` from the official [Ultralytics YOLO11 resources](https://docs.ultralytics.com/models/yolo11/) and place it in the repository root. Keep `yolo11x.pt` available locally if using `auto_annotate.py`.

The reduced requirements file uses package versions recorded in the original environment. Its installation has not been verified in a new virtual environment. The original snapshot contains both OpenCV GUI and headless distributions; the reduced file selects `opencv-python` only.

## Run the scripts

Supply your own permitted media using the filenames shown below. The scripts use paths relative to the repository root.

| Operation | Input | Command |
| --- | --- | --- |
| Image detection | `uploads/traffic.jpg` | `.\.venv\Scripts\python.exe detection/detect_image.py` |
| Video detection | `uploads/traffic_video.mp4` | `.\.venv\Scripts\python.exe detection/detect_video.py` |
| Tracking | `uploads/traffic_video.mp4` | `.\.venv\Scripts\python.exe tracking/vehicle_tracker.py` |
| Counting | `uploads/traffic_video.mp4` | `.\.venv\Scripts\python.exe counting/vehicle_counter.py` |
| Night video | `uploads/night_video.mp4` | `.\.venv\Scripts\python.exe detection/night_detection.py` |

Generated media is written to `outputs/`. The Streamlit prototype can be opened with `.\.venv\Scripts\python.exe -m streamlit run app.py`; it currently accepts an upload and displays its filename, without invoking the analysis pipeline.

## Saved training experiment

`docs/training-run-5/` preserves one experiment's saved configuration, CSV metrics and plots. Its configuration records a pretrained YOLO11n start, three epochs, image size 640 and batch size 16.

The final logged epoch reports:

| Local validation metric | Recorded value |
| --- | ---: |
| Precision | 0.81751 |
| Recall | 0.73827 |
| mAP at IoU 0.50 | 0.83253 |
| mAP at IoU 0.50:0.95 | 0.65182 |

These values come from the saved local validation log. They are not an independently reproduced test benchmark or an overall accuracy claim. The dataset and checkpoints are excluded from the source export. Label quality and train/validation separation require review before using these numbers as evidence of generalization.

For reference, this CLI command follows the saved experiment's core settings and requires restoring a compatible dataset under `dataset/yolo_dataset`:

```powershell
.\.venv\Scripts\yolo.exe detect train model=yolo11n.pt data=data.yaml epochs=3 imgsz=640 batch=16
```

`data.yaml` defines five custom classes: car, bike, auto, bus and lorry. These IDs differ from pretrained COCO IDs; replacing a model requires updating the downstream class mapping too. `test_model.py` expects a separately restored checkpoint at `runs/detect/train/weights/best.pt`.

## Current limitations

- This repository contains standalone analysis scripts and a basic upload UI; it does not contain an implemented FastAPI backend or a complete web frontend.
- The Streamlit uploader's source has adjacent `"png"` and `"jpeg"` strings, which Python joins into `"pngjpeg"`. Separate them with a comma before relying on those upload types.
- Tracking uses all detected classes. The counting script's per-class values filter vehicle classes, but its displayed total uses all unique tracker IDs, so it may include non-vehicle objects.
- Unique-track counting is not directional line-crossing counting and may overcount when tracking IDs change.
- Night preprocessing is implemented; improvement under different lighting conditions has not been established with a separate evaluation.
- The dataset utility shuffles individual frames. A split by source video or capture session is needed to check for leakage between nearby frames.
- The original `training/train.py`, `training/validate.py`, `training/predict.py`, model placeholders and architecture/report placeholders were empty and are omitted from this source export.
- The export was checked for Python syntax, file sizes and source-copy integrity. Model inference, fresh dependency installation and end-to-end runtime behavior were not re-tested during export.

## Model and data assets

The `.gitignore` excludes virtual environments, raw data, uploads, generated videos, runs and model binaries. Distribute custom checkpoints separately with clear download instructions when ready. Dataset and checkpoint availability determine whether the custom experiment can be reproduced.

Third-party packages and pretrained model assets retain their own terms. Dataset provenance and a license for the original project code have not been supplied in this export.

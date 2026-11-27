# AI-Based Maritime Situational Awareness System

Vessel detection and tracking on recorded video, with a live weather panel. Built during an AI internship at Bharat Electronics Limited (BEL), Aug-Sep 2026.

> **Status:** working pipeline and dashboard. The trained weights and the dataset are **not** included in this repo (see Setup), and no accuracy numbers are reported here.

## What it does

- **Detection:** a COCO-pretrained YOLOv8s fine-tuned on six vessel classes from the public ABOships-PLUS dataset: military ship, passenger ship, cruise ship, ferry, sailboat, motorboat.
- **Tracking:** ByteTrack, chosen over the Ultralytics default BoT-SORT after BoT-SORT's camera-motion step dropped track IDs on wave and spray backgrounds.
- **Stabilised output:** per-track majority-vote class smoothing, speed and direction estimates, and IoU-based suppression of duplicate tracks on a single vessel.
- **Interfaces:** a CLI (`main.py`) that writes an annotated video, and a Streamlit dashboard with a video panel, detection list and weather panel (Open-Meteo, no API key).

## Data preparation (the non-obvious parts)

`training/prepare_dataset.py` builds a YOLO-format subset of ABOships-PLUS for the six target classes:

- Fetches only the images it needs through **HTTP range requests** into the remote zip instead of downloading the full ~8 GB archive.
- **Ignores the width/height fields in the dataset's COCO JSON**, which are wrong, and reads real image dimensions from the downloaded files before normalising boxes.
- Retries failed downloads and logs images it cannot fetch.

## Project layout

```
configs/config.py             constants: model path, thresholds, classes, weather location
training/prepare_dataset.py   build the YOLO subset from ABOships-PLUS
training/split_local.py       train/val/test split
training/train.py             fine-tune YOLOv8s (early stopping, VRAM-based batch size)
inference/video_pipeline.py   detector, ByteTrack, smoothing, drawing
dashboard/app.py              Streamlit dashboard
weather/client.py             Open-Meteo client
main.py                       CLI: detect on a video file
```

## Setup

```bash
pip install -r requirements.txt     # install torch from the CUDA index first for GPU use
python training/prepare_dataset.py  # downloads the needed subset
python training/train.py            # writes models/vessel_yolov8s.pt
python main.py path/to/video.mp4 --output out.mp4
streamlit run dashboard/app.py
```

`data/data.yaml` currently holds an absolute path from my machine. Edit `path:` to your local `data/` directory before training.

## Limitations

- No evaluation results are published for the fine-tuned model.
- Speed and direction are in image pixels per second, not real-world units (no camera calibration).
- The weather location in `configs/config.py` is a placeholder, not the camera's real site.

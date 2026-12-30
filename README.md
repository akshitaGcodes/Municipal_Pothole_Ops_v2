# 🚗 Pothole Detector Application

# MUNICIPAL_POTHOLE_OPS

Detects and tracks potholes in road video with a custom-trained **YOLOv8n** model, then writes an annotated video and a session report. Runs locally.

![Detections on a test road](Demos/demo.jpg)

## 📌 Features

- **Detection & tracking:** Uses `model.track` so each unique pothole gets a persistent ID (`PH-1`, `PH-2`, …) and is logged once instead of on every frame.
- **Size & severity estimates:** Computes approximate width and height via Ground Sample Distance (GSD), flagging potholes as **HIGH** (`> 30 cm` wide) or **MODERATE**.
- **Confidence & dynamic labels:** Draws bounding boxes with confidence percentages, IDs, and severity tags.
- **Annotated outputs:** Saves an output video (`pothole_output.mp4`) and a structured session report (`municipal_report.txt`) with `HIGH` vs. `MODERATE` summary totals.

## Quick start

```bash
git clone <your-repo-url>
cd MUNICIPAL_POTHOLE_OPS
pip install -r requirements.txt
python src/app.py
```

By default, it processes `videos/test_road_video1.mp4`. To use another video (or `"0"` for a webcam), change `SOURCE` in `src/app.py`. Press **`q`** to stop the live preview.

**Outputs:** `pothole_output.mp4` and `municipal_report.txt`

## Model performance

Trained on **YOLOv8n** for **50 epochs** (single class: `Potholes`). Full per-epoch log: [`model_info/Results/results.csv`](model_info/Results/results.csv).

| Precision | Recall | mAP@50 | mAP@50-95 | Best F1 |
| :---: | :---: | :---: | :---: | :---: |
| 0.830 | 0.704 | 0.787 | 0.468 | 0.76 at `conf = 0.376` |

*Inference uses `CONF_THRESHOLD = 0.38` to match the peak F1 score.*

### Training curves
![Training Results](model_info/Results/results.png)

### Evaluation curves
| Precision-Recall Curve | F1-Confidence Curve |
| :---: | :---: |
| ![PR Curve](model_info/BoxCurve/BoxPR_curve.png) | ![F1 Curve](model_info/BoxCurve/BoxF1_curve.png) |

### Confusion matrix & validation predictions
| Normalized Confusion Matrix | Validation Predictions |
| :---: | :---: |
| ![Confusion Matrix](model_info/ConfusionMatrix/confusion_matrix_normalized.png) | ![Validation Batch](model_info/TrainandValBatch/val_batch2_pred.jpg) |


## 📂 Repository Layout

```text
MUNICIPAL_POTHOLE_OPS/
├── Demos/              # Sample reports, output videos
|   ├── Reports/ 
|   ├── Videos/ 
|   ├── demo.jpg
├── src/app.py          # Detection, tracking, GSD sizing & report script
├── models/best.pt      # Trained YOLOv8n weights
├── videos/             # Test road videos
├── docs/               # Project presentation
├── model_info/         # Training results, CSV log, and evaluation plots
|   ├── BoxCurve/ 
|   ├── ConfusionMatrix/ 
|   ├── Results/
|   ├── TrainandValBatch/ 
├── requirements.txt    # Python dependencies
├── README.md
└── LICENSE
```

## Limitations

- **Simulated GPS:** Coordinates are simulated near a base location rather than read from a real GPS receiver.
- **Approximate sizing:** Size estimates assume a nadir (straight-down) camera at a fixed **5 m** altitude; angled footage will skew centimeter estimates and severity ratings.

## Next steps

- Read real GPS coordinates from a flight log or telemetry stream.
- Add camera-angle (perspective) correction for more reliable sizing on angled video.

## License

MIT

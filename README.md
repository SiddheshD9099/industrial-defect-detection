# Industrial Steel Surface Defect Detection using YOLO11n

An AI-powered computer vision project for detecting and classifying defects on steel surfaces using **YOLO11n** and the **NEU-DET dataset**.

The system identifies defect categories and their locations using object detection. It uses ONNX Runtime for CPU-based inference, a configurable inspection triage mechanism, SQLite for inspection history, and CSV/HTML report generation.

## Project Overview

Manual inspection of steel surfaces can be time-consuming and inconsistent. This project explores how deep learning-based object detection can assist in identifying surface defects and organizing inspection outcomes.

The system detects six categories of steel surface defects and processes predictions through a configurable rule-based triage layer.

## Dataset

**Dataset:** NEU-DET (Northeastern University Surface Defect Database)

- Total images: 1,800
- Image type: Grayscale
- Task: Object detection
- Original annotation format: Pascal VOC XML
- Training annotation format: YOLO TXT

### Defect Classes

| Class ID | Defect |
|---|---|
| 0 | Crazing |
| 1 | Inclusion |
| 2 | Patches |
| 3 | Pitted Surface |
| 4 | Rolled-in Scale |
| 5 | Scratches |

The dataset provides bounding-box annotations identifying the location and category of each defect. These annotations are converted into YOLO format for model training.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| YOLO11n | Object detection model |
| Ultralytics | Model training and export |
| PyTorch | Deep learning framework |
| Google Colab GPU | Model training |
| ONNX | Portable model representation |
| ONNX Runtime | CPU-based model inference |
| OpenCV | Image processing and visualization |
| NumPy | Numerical and array operations |
| SQLite | Inspection history and reviewer decisions |
| YAML | Model and triage configuration |
| CSV / HTML | Inspection report generation |
| Git & GitHub | Version control |

## Project Workflow

1. **Dataset preparation:** Load NEU-DET images and existing Pascal VOC XML annotations.
2. **Annotation conversion:** Convert XML bounding boxes into YOLO TXT format using normalized coordinates.
3. **Model training:** Train YOLO11n using Ultralytics and PyTorch on Google Colab GPU.
4. **Model export:** Save the trained checkpoint as `best.pt` and export the model to `best.onnx`.
5. **CPU inference:** Execute the ONNX model using ONNX Runtime with the CPU execution provider.
6. **Detection processing:** Process predicted classes, confidence scores, and bounding boxes. Apply Non-Maximum Suppression (NMS) to remove redundant overlapping detections.
7. **Performance benchmarking:** Measure inference latency using p50 and p95 statistics.
8. **Inspection triage:** Apply configurable rules to categorize inspection outcomes.
9. **Database logging:** Store inspection records and reviewer decisions in SQLite.
10. **Report generation:** Generate inspection summaries in CSV and HTML formats.

## Inspection Triage System

The project includes a configurable rule-based triage layer that evaluates detection results and assigns inspection outcomes.

| Status | Meaning |
|---|---|
| PASS | No configured condition requiring further action was triggered. |
| HUMAN_REVIEW | Inspection requires manual verification. |
| AUTO_FLAG | Inspection meets configured conditions for automatic flagging. |

Triage configuration is maintained separately in `configs/triage.yaml`, allowing settings such as model paths, image size, confidence gates, and report paths to be managed without changing the inference code.

## Human Review Workflow

The project includes a command-line review utility that allows human reviewers to update inspection decisions stored in SQLite.

This provides a way to record manual verification alongside automated detection results, supporting an inspection workflow where uncertain or flagged cases can be reviewed.

## Inference and Deployment

The trained YOLO11n model is exported from PyTorch checkpoint format (`.pt`) to ONNX (`.onnx`).

ONNX Runtime executes the exported model using `CPUExecutionProvider`, allowing inference on a standard CPU without requiring a dedicated GPU.

OpenCV handles image processing and visualization, while NumPy supports numerical operations.

## Performance Benchmarking

The batch inspection pipeline measures inference latency using:

- **p50 latency:** Median inference latency.
- **p95 latency:** Latency below which 95% of measured observations fall.

These measurements help understand inference performance and consistency.

Actual benchmark results depend on the hardware, image size, and runtime configuration.

## Repository Structure

```text
industrial-defect-detection/
│
├── configs/
│   └── triage.yaml
│
├── src/
│   ├── prepare_neu_yolo.py
│   ├── train_export.py
│   ├── inspect_batch.py
│   └── review_cli.py
│
├── models/
│   ├── best.pt
│   └── best.onnx
│
├── data/
│   ├── raw/
│   │   └── NEU-DET/
│   │       ├── train/
│   │       └── validation/
│   │
│   └── yolo/
│       ├── images/
│       ├── labels/
│       └── data.yaml
│
├── outputs/
│   ├── reports/
│   │   ├── inspections.db
│   │   ├── inspection_summary.csv
│   │   └── inspection_report.html
│   │
│   └── samples/
│       └── annotated detections
│
├── runs/
│
├── .gitignore
├── requirements.txt
└── README.md
```

**Note:** Dataset files, generated outputs, training logs, and model artifacts may be excluded from Git using `.gitignore`. The ONNX model can optionally be included if its size and repository limits permit.

## Installation

Clone the repository:

```bash
git clone https://github.com/SiddheshD9099/industrial-defect-detection.git)
cd industrial-defect-detection
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

### 1. Prepare the dataset

```bash
python src/prepare_neu_yolo.py
```

This converts the original Pascal VOC annotations into YOLO format and prepares the dataset configuration.

### 2. Train and export the model

```bash
python src/train_export.py
```

This runs the YOLO11n training and model export workflow.

### 3. Run batch inspection

```bash
python src/inspect_batch.py
```

This executes CPU-based ONNX inference, processes detections, benchmarks latency, applies triage rules, and logs inspection results.

### 4. Review inspection decisions

```bash
python src/review_cli.py
```

This opens the command-line review workflow for updating human reviewer decisions in SQLite.

*Ensure the required dataset and model files are available locally before running the scripts.*

## Key Concepts Demonstrated

- Computer Vision and object detection
- CNN-based deep learning
- YOLO11n model training and inference
- Pascal VOC to YOLO annotation conversion
- Model export and ONNX Runtime deployment
- CPU-based inference optimization
- Confidence filtering and Non-Maximum Suppression
- Inference latency benchmarking
- Rule-based inspection triage
- SQLite database integration
- Human-in-the-loop review workflow
- Automated CSV and HTML reporting

## Limitations and Future Improvements

- Evaluate generalization on additional real-world manufacturing images.
- Improve robustness across different lighting and camera conditions.
- Optimize inference latency for production environments.
- Expand configurable inspection and triage rules.
- Evaluate model performance using precision, recall, F1-score, and mAP.
- Explore integration with industrial inspection systems.

## Disclaimer

This project is intended for educational and demonstration purposes. Automated predictions should not replace validated industrial quality-control procedures without appropriate testing and verification.

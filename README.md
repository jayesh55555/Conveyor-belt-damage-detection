# 🚀 Conveyor Belt Damage Detection using PatchCore

This repository contains a specialized **anomaly detection pipeline** designed to automatically identify and localize damage on industrial conveyor belts.

---

## 🔍 Problem Statement

The goal is to maintain belt integrity by identifying two primary issues:

- **Scratch Defects:** Abrasions or gouges on the belt surface.
- **Edge Damage:** Fraying or structural compromises along the belt borders.

**The Challenge:** The available dataset includes **ROI (Region of Interest)** annotations for the belt itself but lacks explicit labels for defects. This makes traditional supervised object detection (like YOLO) impractical.

---

## 🧠 The Approach: Why PatchCore?

Because we lack labeled "bad" data, we treat this as an **Out-of-Distribution (OOD)** problem.

### ✅ PatchCore (Anomaly Detection)

Instead of teaching the model what "damage" looks like, we teach it what a **perfect belt** looks like.

- **Feature Memory:** It stores a representative "memory bank" of normal patches.
- **Deviation Detection:** Any part of a new image that looks significantly different from the stored memory is flagged as an anomaly.

---

## 🔧 Pipeline Overview

The system processes raw footage through the following stages:

1. **Image Input:** Raw high-res capture.
2. **ROI Extraction:** Crops the image to focus only on the belt surface, removing background noise.
3. **Feature Extraction:** Deep features are pulled using a pre-trained backbone.
4. **PatchCore Processing:** Comparison against the "normal" memory bank.
5. **Heatmap Generation:** Highlighting "suspicious" pixels.
6. **Thresholding & Post-processing:** Converting heatmaps into actionable **Bounding Boxes**.

---

## ⚙️ Model Specifications

| Component | Detail |
| :--- | :--- |
| **Backbone** | Wide-ResNet50-2 |
| **Method** | PatchCore |
| **Framework** | PyTorch |
| **Similarity Search** | FAISS (Optimized for CPU) |

---

## 📂 Project Structure

```text
.
├── pipeline.py          # Main inference script
├── requirements.txt     # Dependency list
├── README.md            # Documentation
└── sample_outputs/      # Visual & data results
    ├── sample1.jpg      # Annotated image
    ├── sample1.json     # Bbox coordinates
    └── ...
```

---

## 🚀 Getting Started

### Installation

```bash
pip install -r requirements.txt
```

### Running Inference

Execute the pipeline by pointing it to your image directory and model weights:

```bash
python pipeline.py \
  --image_dir /path/to/images \
  --output_dir /path/to/output \
  --label_dir /path/to/labels \
  --model model_weights.pkl \
  --threshold 2370.73
```

---

## 📊 Output Format

For every processed image, the pipeline generates two types of output:

### 🖼️ Annotated Visuals

Detected regions are enclosed in colored bounding boxes:

- 🟥 **Red:** Edge Damage
- 🟧 **Orange:** Surface Scratch

### 📄 Data (JSON)

Structural data for integration with downstream maintenance logs:

```json
{
  "1": {
    "bbox_coordinates": [x_min, y_min, x_max, y_max]
  },
  "2": {
    "bbox_coordinates": [x_min, y_min, x_max, y_max]
  }
}
```

---

## 💡 Key Design Decisions

- **Unsupervised Learning:** Leveraged anomaly detection to bypass the need for expensive, manual defect labeling.
- **Precision Cropping:** ROI extraction ensures the model doesn't waste time analyzing the factory floor.
- **Actionable Geometry:** Converted abstract anomaly heatmaps into standard bounding boxes for easier interpretation by technicians.
- **Balanced Sensitivity:** Fine-tuned thresholds to minimize "false alarms" on dirty but undamaged belts.

---

## 📈 Results

- **Versatile Detection:** Successfully identifies both localized scratches and linear edge fraying.
- **Clean Outputs:** Provides structured JSON for automated reporting.
- **Robustness:** High accuracy on standard belt textures with low false-positive rates.

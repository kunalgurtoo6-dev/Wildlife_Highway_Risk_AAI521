# Drone Based Highway Wildlife Collision Risk Prediction

This project presents a computer vision prototype for highway wildlife collision risk assessment that combines:

* **Aerial Wildlife Object Detection** (Fine-tuned Ultralytics YOLO11n model trained on the Wildlife Aerial Imagery Dataset)
* **Explicit Roadway Geometry** (Native-resolution polygon definitions persisted in JSON and rasterized via OpenCV)
* **Nested Spatial Proximity Buffers** (Cumulative morphological dilation generating road, critical, and warning binary masks)
* **Deterministic Spatial Risk Classification** (Mutually exclusive tier assignment mapping bounding box centers into `ON_ROAD`, `CRITICAL`, `WARNING`, and `LOW` categories)

The goal is to separate animal detection from spatial corridor geometry—estimating bounding boxes with a lightweight detector while mapping box midpoints into auditable, scene-specific road proximity tiers.

---

## Project Overview

The complete implementation is available in the project notebook and repository files (`Team01_FinalReport.pdf`, presentation deck, and Jupyter/Colab notebook).

The system follows a multi-stage computer vision and spatial analysis workflow:

1. **Dataset Integrity & Partitioning:** Audits image-label pairs across the Wildlife Aerial Imagery Dataset (WAID), verifying class IDs, normalized coordinates, and image resolutions while partitioning the original training data (seed 42) into 1,562 training and 391 validation images alongside 402 held-out test images.
2. **Transfer Learning & Detector Training:** Fine-tunes pretrained `YOLO11n` weights on the WAID training split using AdamW optimization and early stopping (best checkpoint saved at epoch 19).
3. **Validation Confidence Sweep:** Evaluates confidence thresholds from `0.05` to `0.65` on the validation set, selecting an operational confidence threshold of `0.10` to prioritize recall for collision-risk screening.
4. **Roadway Polygon Rasterization:** Defines manual road corridor polygons at native image resolution (`1,018 × 572` pixels) for reference scenes (`dataset_2730` and `dataset_2756`) and renders binary masks (`0` and `255`) using OpenCV `fillPoly`.
5. **Morphological Proximity Expansion:** Applies OpenCV elliptical morphological dilation (`51 × 51` and `141 × 141` kernels) to generate cumulative `CRITICAL` (25-pixel radius) and `WARNING` (70-pixel radius) proximity bands.
6. **Integrated Inference & Risk Tiering:** Runs `best.pt` inference (`imgsz=640`, `conf=0.10`, `iou=0.35`), computes each detection's bounding box midpoint, and assigns a mutually exclusive spatial hazard tier (`ON_ROAD` > `CRITICAL` > `WARNING` > `LOW`).

---

## System & Pipeline Architecture

### 1. Dataset & Integrity Module
* **Source:** Wildlife Aerial Imagery Dataset (WAID) comprising 2,355 images across 10 wildlife classes (`Sheep`, `Cattle`, `Seal`, `Camelus`, `Kiang`, `Zebra`, `Crocodile`, `Elephant`, `Deer`, `Horse`).
* **Splits:**
  * **Training:** 1,562 images (fit detector weights)
  * **Validation:** 391 images (monitor training and select confidence threshold)
  * **Test:** 402 images / 4,770 ground-truth animal instances (final detector evaluation)
* **Audits:** Confirms zero missing/orphan labels, valid normalized YOLO coordinates, and native resolution preservation (`1,018 × 572` predominant resolution).

### 2. Wildlife Object Detector (`YOLO11n`)
* **Architecture & Training:** Pretrained `YOLO11n` fine-tuned via Ultralytics (`8.4.224`) on a Tesla T4 GPU (`imgsz=416`, `batch=4`, `AdamW`, initial `lr=0.000714`, patience `7` epochs, best weights at epoch `19` of `26`).
* **Operating Point:** Selected confidence threshold `0.10` and NMS IoU `0.35` to minimize missed wildlife near roadways.

### 3. Spatial Road Mask & Buffer Generator
* **Polygon Serialization:** Stores native `(x, y)` roadway vertices and dimensions in JSON (`18` vertices for `dataset_2730`; `10` vertices for `dataset_2756`).
* **Binary Masking & Dilation:**
  * `road_mask`: Exact roadway corridor rasterized via `cv2.fillPoly` (`0` / `255`).
  * `critical_expanded_mask`: Cumulative 25-pixel radius expansion (`51 × 51` elliptical kernel).
  * `warning_expanded_mask`: Cumulative 70-pixel radius expansion (`141 × 141` elliptical kernel).

### 4. Spatial Hazard Classifier
* **Midpoint Projection:** Maps integer bounding box corners `(x₁, y₁, x₂, y₂)` to floor-divided center coordinates `((x₁ + x₂) // 2, (y₁ + y₂) // 2)` clipped to image bounds.
* **Hierarchical Lookup Logic:**
  1. `road_mask[y, x] == 255` $\rightarrow$ **`ON_ROAD`**
  2. `critical_expanded_mask[y, x] == 255` $\rightarrow$ **`CRITICAL`**
  3. `warning_expanded_mask[y, x] == 255` $\rightarrow$ **`WARNING`**
  4. Otherwise $\rightarrow$ **`LOW`**

---

## Pipeline Flow

```text
WAID Aerial Image 
  → YOLO11n Inference (conf=0.10, iou=0.35) 
  → Bounding Box Center Extraction ((x1 + x2)//2, (y1 + y2)//2) 
  → Hierarchical Mask Lookup (Road → Critical 25px → Warning 70px) 
  → Mutual-Exclusive Risk Tier (ON_ROAD / CRITICAL / WARNING / LOW) & Visual Overlay
```

---

## Evaluation & Validation Summary

### 1. Held-Out Test Set Detector Performance (402 Images / 4,770 Instances)
* **Ultralytics Standard Evaluation:**
  * **Precision:** `0.778`
  * **Recall:** `0.681`
  * **mAP@50:** `0.735`
  * **mAP@50–95:** `0.363`
* **Fixed Operating Point Evaluation (`conf=0.10`, `IoU=0.50`):**
  * **Total Predictions:** `6,354` (`3,827` TP, `2,527` FP, `943` FN)
  * **Precision:** `60.23%`
  * **Recall:** `80.23%`
  * **F1 Score:** `68.81%`

### 2. Validation Confidence Threshold Sweep (391 Images)
* `conf=0.05`: Precision `41.37%` | Recall `83.15%` | F1 `55.25%`
* `conf=0.10` *(Selected)*: Precision `53.82%` | Recall `81.00%` | F1 `64.67%`
* `conf=0.25` *(Peak F1)*: Precision `77.99%` | Recall `73.64%` | F1 `75.75%`
* `conf=0.50`: Precision `92.03%` | Recall `46.26%` | F1 `61.57%`

### 3. Spatial Mask & Simulated Point Verification
* **Mask Area Audit (`1,018 × 572` = `582,296` total pixels):**
  * `dataset_2730`: Road `76,003 px` (`13.05%`) | Critical `128,207 px` (`22.02%`) | Warning `222,251 px` (`38.17%`)
  * `dataset_2756`: Road `60,522 px` (`10.39%`) | Critical `86,600 px` (`14.87%`) | Warning `138,354 px` (`23.76%`)
* **Simulated Coordinate Checks:** `8 of 8` benchmark coordinates across both scenes returned their exact expected tiers (`ON_ROAD`, `CRITICAL`, `WARNING`, `LOW`).

### 4. Multi-Scene Integrated Evaluation (`conf=0.10`, `iou=0.35`)
* **`dataset_2730`:** `16` detections $\rightarrow$ `4` `ON_ROAD`, `0` `CRITICAL`, `0` `WARNING`, `12` `LOW`
* **`dataset_2756`:** `3` detections $\rightarrow$ `1` `ON_ROAD`, `0` `CRITICAL`, `0` `WARNING`, `2` `LOW`
* **Combined Total:** `19` detections $\rightarrow$ `5` `ON_ROAD`, `14` `LOW`

---

## Key Insights

* **Separation of Detection and Geometry Enhances Auditability:** Representing roadways as native-resolution binary masks allows spatial assumptions and buffer distances to be visually inspected and verified independently from neural network weights.
* **Recall-Oriented Thresholding Captures Corridor Hazards:** Lowering the confidence threshold to `0.10` recovers `80.23%` of test animals (`+305` true positives on validation over `0.25`), which is critical when missed detections near roads carry higher safety costs than false alerts.
* **Localization Tightness Impacts Boundary Tiers:** The `0.372` gap between `mAP@50` (`0.735`) and `mAP@50–95` (`0.363`) highlights that minor bounding-box center shifts can move borderline detections across adjacent proximity zones.

---

## Limitations

* **Manual Scene Polygons:** Road masks were manually traced for two reference scenes (`dataset_2730` and `dataset_2756`) rather than segmented automatically across arbitrary aerial footage.
* **Pixel-Space Buffers vs. Ground Distance:** Dilation radii (`25 px` and `70 px`) operate in image pixel space without camera altitude calibration or perspective correction to real-world meters.
* **Static Single-Frame Analysis:** Evaluating individual frames captures spatial proximity but does not model animal velocity, heading trajectory, or vehicle speed.
* **False Positives at Low Confidence:** Operating at `conf=0.10` introduces false-positive detections (including non-wildlife objects such as vehicles on roadways) and lacks independent ground-truth risk tier labels for end-to-end tier accuracy scoring.

---

## Future Work

* **Automated Road Segmentation:** Integrate a semantic segmentation model (e.g., SegFormer or U-Net) to generate dynamic road masks automatically across unseen drone flight paths.
* **Calibrated Ground Distance Mapping:** Incorporate drone telemetry (altitude, gimbal pitch, focal length) to convert pixel buffers into metric ground-distance safety zones.
* **Multi-Object Tracking & Trajectory Prediction:** Add temporal tracking (e.g., ByteTrack or BoT-SORT) across video frames to estimate animal movement vectors toward road corridors.
* **End-to-End Annotated Highway Benchmark:** Evaluate the integrated pipeline on independently annotated highway-wildlife datasets containing both bounding boxes and ground-truth proximity tier labels.

---

## Tech Stack

* **Language:** Python 3
* **Object Detection:** Ultralytics (`YOLO11n`)
* **Computer Vision & Masking:** OpenCV (`cv2.fillPoly`, `cv2.dilate`, `cv2.getStructuringElement`), Pillow
* **Data Processing & Visualization:** NumPy, Pandas, Matplotlib, JSON
* **Environment:** Google Colab (Tesla T4 GPU) / Jupyter Notebook

---

## How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/kunalgurtoo6-dev/Wildlife_Highway_Risk_AAI521.git
   cd Wildlife_Highway_Risk_AAI521
   ```
2. **Install Python dependencies:**
   ```bash
   pip install ultralytics opencv-python numpy pandas matplotlib
   ```
   *(Or use `pip install -r requirements.txt` if running locally with a requirements file.)*
3. **Prepare the Dataset & Weights:**
   * Download the **Wildlife Aerial Imagery Dataset (WAID)** and configure the dataset YAML paths, or load the pre-trained `best.pt` checkpoint.
4. **Run the Notebook:**
   * Open the project `.ipynb` notebook in **Google Colab** or **Jupyter Lab** and execute all cells sequentially to reproduce dataset audits, YOLO11n training/validation, road mask generation, and integrated risk overlays.

---

## Authors

* **Karthik Mekala**
* **Kalyan Brata Majumder**
* **Kunal Gurtoo**

**Course:** AAI-521-IN1 — Applied Computer Vision for AI (MS in Applied Artificial Intelligence, University of San Diego)  
**Instructor:** Professor Azka Azka
# Human Emotion Recognition from Body Motion

An end-to-end Computer Vision and Deep Learning system that recognizes human emotional states strictly from **temporal body motion dynamics** extracted from video sequences, without relying on facial expressions.

![Python](https://img.shields.io/badge/Python-3.11-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green.svg)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose%20Estimation-orange.svg)

---

## 1. Motivation & Core Idea

Conventional affective computing and emotion recognition systems rely predominantly on facial expression analysis. However, in real-world scenarios such as long-range surveillance, robotics, social signal processing, and low-resolution camera setups, faces are frequently occluded, blurred, turned away, or completely invisible.

This project investigates whether **spatio-temporal body motion dynamics alone** provide sufficient discriminative signals to recognize human affective states.

Rather than feeding computationally heavy RGB video pixels directly into large 3D Convolutional Neural Networks, this pipeline abstracts the human body into a compact **3D skeleton representation** (33 landmarks) and explicitly models its kinematics (position coordinates and velocity vectors) over time using a Recurrent Neural Network (LSTM).

```text
Input Video (.mp4)
       ↓
[OpenCV Video Capture]  (Frame extraction, adaptive downsampling to 640px)
       ↓
[MediaPipe Pose Lite]   (33 body landmarks per frame: x, y, z, visibility)
       ↓
[Pose Preprocessing]    - Centroid Tracking & Jump Suppression (single-target lock)
                        - Temporal Smoothing (moving average filter to eliminate pixel jitter)
                        - Translation Normalization (centered at hip midpoint)
                        - Scale Normalization (normalized by shoulder distance)
                        - Kinematic Feature Extraction (velocity: dx, dy, dz)
                        - Uniform Temporal Sampling / Padding (fixed T=60)
       ↓
[PyTorch LSTM Network]  (2-layer LSTM, hidden_size=128, dropout=0.3)
       ↓
[Classification Head]   Softmax over 4 classes: Happy, Sad, Angry, Neutral
       ↓
[Visualized Output]     Annotated MP4 (H.264) with Skeleton Overlay + Real-time HUD Metrics
```

---

## 2. Key Engineering & Research Decisions

### 2.1. Why Pose Estimation over Raw Pixels?
* **Drastic Dimension Reduction:** Reduces millions of RGB pixels per frame down to an ultra-compact feature vector ($60 \text{ frames} \times 198 \text{ features}$), completely preventing visual background overfitting.
* **Environmental Invariance:** Strips away confounding variables such as background textures, room lighting, skin tone, clothing style, and facial appearance bias.

### 2.2. Robust Pose Preprocessing & Normalization
* **Translation Invariance:** Origin is shifted to the midpoint between the left and right hips:
  $$\mathbf{p}'_i = \mathbf{p}_i - \frac{\mathbf{p}_{\text{left\_hip}} + \mathbf{p}_{\text{right\_hip}}}{2}$$
* **Scale Invariance:** All coordinates are divided by the shoulder distance ($\|\mathbf{p}_{\text{left\_shoulder}} - \mathbf{p}_{\text{right\_shoulder}}\|$), making the representation invariant to subject camera distance.
* **Temporal Smoothing & Motion Kinematics:** A 3-frame moving average filter eliminates high-frequency sensor jitter from MediaPipe. Explicit first-order velocity vectors $\mathbf{v}_t = \mathbf{p}_t - \mathbf{p}_{t-1}$ are concatenated with positional coordinates to capture movement speed, vigor, and sudden accelerations.

### 2.3. Subject-Independent Split (Preventing Data Leakage)
To prevent the model from memorizing the specific physical mannerisms of individual actors rather than true emotional patterns, the dataset is split strictly by **Subject ID**:
* Videos of Actor $A$ appear **only** in the Training set.
* Videos of Actor $B$ appear **only** in the Validation / Test set.

---

## 3. Project Structure

```text
human_body/
├── data/
│   ├── raw/                 # Raw video clips categorized by emotion (happy, sad, angry, neutral)
│   └── processed/           # Pre-extracted normalized pose sequences (.npy) & manifest
├── src/
│   ├── config.py            # Central configuration & hyperparameters
│   ├── video.py             # OpenCV video reading and metadata extraction
│   ├── pose.py              # Single-target continuity tracking & MediaPipe Lite extractor
│   ├── preprocessing.py     # Smoothing, translation/scale normalization & velocity computation
│   ├── dataset.py           # PyTorch Dataset, Data Augmentation & Subject-independent split
│   ├── model.py             # LSTM and GRU temporal sequence architectures
│   ├── train.py             # Training loop with validation and best-checkpoint saving
│   ├── evaluate.py          # Macro F1, Precision, Recall, Confusion Matrix & Loss curves
│   ├── extract_dataset.py   # Batch offline dataset feature extractor (.npy)
│   ├── predict.py           # Single-video inference CLI
│   └── visualize_demo.py    # End-to-end MP4 H.264 visualizer with Skeleton & HUD
├── results/
│   ├── models/              # Checkpoints (best_model_real.pth)
│   ├── metrics.json         # Evaluation metrics
│   ├── confusion_matrix.png # Confusion matrix plot
│   └── training_curves.png  # Training and validation loss curves
├── requirements.txt         # Dependencies
├── .gitignore
└── README.md
```

---

## 4. Empirical Error Analysis & Real-World Insights

During empirical testing on real-world in-the-wild video clips, several key challenges and failure modes were systematically identified and analyzed:

### 4.1. The "High-Arousal" Ambiguity (Happy vs. Angry Confusion)
* **Observed Failure:** A video of two men cheerfully walking and talking (`happy`) was classified as `angry` with high confidence ($73.8\%$).
* **Root Cause Analysis:** Both Happiness and Anger belong to the **High-Arousal** quadrant in Russell's Circumplex Model of Affect. In terms of physical body kinematics, both states exhibit high joint velocities, rapid arm swings, and frequent torso posture shifts. Without subtle facial or vocal cues, kinematic velocity alone can confuse celebratory arm gestures with agitated arm gestures.

### 4.2. Multi-Person Landmark Flicker & Virtual Acceleration
* **Observed Failure:** When two subjects walk side-by-side, single-person pose estimators intermittently switch tracking targets between frames.
* **Mathematical Consequence:** An instantaneous switch from Person A to Person B in $0.03\text{s}$ generates a massive artificial displacement vector ($\Delta \mathbf{p}_t \gg 1.0$). The LSTM interprets this sudden high-frequency spike as an explosive jerk motion (typical of Anger).
* **Mitigation Implemented:** Added **Centroid Continuity Tracking & Outlier Jump Suppression** in `src/pose.py` to lock onto a single primary target and reject unnatural inter-frame coordinate leaps.

### 4.3. Object Occlusion & Asymmetric Motion (e.g., Carrying a Bag)
* **Observed Failure:** A pedestrian walking with a briefcase/handbag was classified with maximum uncertainty across all 4 classes ($\sim 25\%$ each: Happy $28.9\%$, Neutral $27\%$, Sad $23\%$, Angry $22\%$).
* **Root Cause Analysis:** Carrying an object constrains one arm to a near-static hold while the other arm swings freely. This asymmetric motion violates the baseline gait assumption learned from unencumbered walking clips, causing the LSTM classification head to enter a **Maximum Entropy** state (distributing probabilities evenly across all classes).

### 4.4. The Data Scope Constraint
* **Finding:** Deep Learning architectures (such as 2-layer LSTMs with $>300,000$ parameters) require broad diversity across camera angles, walking speeds, and object interactions to generalize effectively. 
* **Conclusion:** The underlying mathematical and engineering pipeline is fully functional and scalable. Increasing the dataset volume from a small proof-of-concept subset to hundreds of diverse video clips will directly resolve class ambiguity and bridge the generalization gap.

---

## 5. Installation & Usage

### 5.1. Setup Environment
```powershell
# Create and activate virtual environment (Python 3.10 or 3.11 recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
pip install mediapipe==0.10.21 imageio imageio-ffmpeg
```

### 5.2. Prepare Dataset
Place video clips into `data/raw/` organized by emotion:
```text
data/raw/
  ├── happy/    (e.g., person1_happy_01.mp4)
  ├── sad/      (e.g., person1_sad_01.mp4)
  ├── angry/    (e.g., person1_angry_01.mp4)
  └── neutral/  (e.g., person1_neutral_01.mp4)
```

### 5.3. Execute the Full Pipeline

**Step 1: Batch Feature Extraction**
Extracts 3D skeleton sequences and saves normalized `.npy` tensors:
```powershell
python -m src.extract_dataset
```

**Step 2: Train Model with Data Augmentation**
Trains the sequence classifier with early checkpointing on validation loss:
```powershell
python -m src.train
```

**Step 3: Evaluate Test Performance**
Generates classification reports, confusion matrix, and training curves:
```powershell
python -m src.evaluate
```

**Step 4: Generate End-to-End Visual Demo**
Produces an annotated MP4 video with real-time skeleton overlay and HUD confidence metrics:
```powershell
python -m src.visualize_demo --video data/raw/happy/person1_happy_01.mp4
```
*The output video is saved at `results/demo_visualized_*.mp4` (encoded in H.264, directly playable on Windows Media Player, browsers, and mobile devices).*

---

## 6. Limitations & Future Directions

* **Acted vs. Natural Behavior:** Posed emotional walking datasets often exhibit exaggerated physical gestures compared to subtle real-world body language.
* **Camera Perspective Variance:** Extreme camera angles or heavy occlusions can introduce noise into MediaPipe 3D joint estimations.
* **Future Work:**
  * Implementing **Spatio-Temporal Graph Convolutional Networks (ST-GCN)** to model the physical biomechanical connections between joints as graph edges.
  * Integrating **Temporal Transformers** with multi-head self-attention to capture long-range kinematic dependencies.
# ASL to All Languages

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-000000?style=for-the-badge)
![Computer Vision](https://img.shields.io/badge/Computer%20Vision-0078D4?style=for-the-badge)
![Models](https://img.shields.io/badge/Deep%20Learning%20Models-5-blue?style=for-the-badge)
![Classes](https://img.shields.io/badge/Classes-29-purple?style=for-the-badge)
![Academic Accuracy](https://img.shields.io/badge/Reported%20Academic%20Accuracy-99.5%25-success?style=for-the-badge)


## Recovered MobileNet — verified local demo

The original Keras 3.3.3 HDF5 model failed legacy deserialization under modern
Keras. The original MobileNet architecture was rebuilt with no new pretrained
weights, and the saved weights loaded successfully into a 29-class model
(3,363,805 parameters). The recovered checkpoint was saved locally in modern
Keras format and is now committed at [models/mobilenet.keras](models/mobilenet.keras). On December 27, 2026, the recovered model loaded successfully and all 28 repository sample predictions were correct. Three automated inference tests passed on Windows / Python 3.12.16.

The recovered file is included at `models/mobilenet.keras`. From the project root in the configured Python 3.12 environment, run:

```powershell
python -m unittest discover -s tests -v
python -m src.smoke_test
python -m streamlit run app/streamlit_app.py
```

The sample evaluation uses the 28 repository images (no del sample); it is not
a full-dataset accuracy estimate. Streamlit classifies individual still images
and allows manual confirmation to compose text. This is fingerspelling, not
full ASL-to-language translation. The static model cannot fully represent
motion-dependent signs such as J and Z.

### Verified sample results

| Metric | Result |
| --- | ---: |
| Repository sample images | 28 |
| Correct predictions | 28 |
| Sample-only accuracy | **100% (28/28)** |
| Missing sample class | `del` |
| Inference unit tests | 3/3 passed |
| Recovered model parameters | 3,363,805 |

[Metrics JSON](results/mobilenet_sample/metrics.json) · [Per-image predictions](results/mobilenet_sample/predictions.csv)

**Important:** the sample set contains one image per represented class and is not an independent full-dataset evaluation. The original academic poster's 99.5% is historical and has not been independently reproduced; the two figures are not comparable.

### ASL Studio

![MobileNet prediction for W in the local Streamlit application](assets/demo/asl-studio-upload.webp)

Local functional checks confirmed image upload, camera snapshot (W), manual sign confirmation, and text composition/export (HELLO, reported by the project owner). The camera image is not published to protect personal surroundings. Model scores are uncalibrated, and a successful camera example does not establish general webcam accuracy. The application is locally tested, not publicly hosted.

To rebuild from the original HDF5 file:

```powershell
python -m src.recover_model --source "path/to/mobilenet.h5"
```


## Project Overview

ASL to All Languages is an AI-powered American Sign Language
(ASL) alphabet recognition project developed using Deep Learning
and Computer Vision.

The project aims to improve accessibility and bridge communication
gaps between sign language users and the wider community.

Originally developed as a graduation project at Yarmouk University
in 2024, the repository has been refactored into a modular,
maintainable, and memory-efficient machine learning codebase.

The original academic prototype demonstrates text and voice output,
while the current source code focuses on image classification,
model training, evaluation, prediction and interactive fingerspelling with text export.

---

## Key Features

- American Sign Language alphabet recognition.
- Classification across 29 categories.
- Five deep learning architectures.
- Transfer learning using pretrained models.
- Image preprocessing and normalization.
- Training, validation, and testing workflows.
- Memory-efficient TensorFlow data pipelines.
- Batch-based image loading.
- Model performance evaluation.
- Classification reports and confusion matrices.
- Image prediction with confidence scores.
- Modular and reusable Python code.
- Academic project documentation and demonstration.
- Recovered MobileNet checkpoint and local Streamlit interface with text composition.

---

## Deep Learning Models

| Model | Architecture Type |
|-------|-------------------|
| Custom CNN | Convolutional Neural Network |
| VGG16 | Transfer Learning |
| VGG19 | Transfer Learning |
| ResNet50 | Transfer Learning |
| MobileNet | Lightweight Transfer Learning |

The project supports multiple architectures to explore different
approaches to image classification, computational efficiency,
and recognition performance.

---

## System Architecture

```mermaid
flowchart TD
    A[ASL Image Dataset] --> B[Data Loading]
    B --> C[Image Preprocessing]
    C --> D[Dataset Splitting]
    D --> E[Training Dataset]
    D --> F[Validation Dataset]
    D --> G[Test Dataset]
    E --> H[Deep Learning Model]
    F --> H
    H --> I[Trained Model]
    I --> J[Model Evaluation]
    G --> J
    I --> K[Image Prediction]
    K --> L[Predicted Class and Confidence]
```

---

## Dataset

The project uses the ASL Alphabet dataset available on Kaggle.

[ASL Alphabet Dataset](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

### Dataset Characteristics

| Property | Value |
|----------|-------|
| Training Images | 87,000 |
| Number of Classes | 29 |
| Image Input Size | 64 x 64 |
| Color Channels | 3 |
| Training Split | 70% |
| Validation Split | 15% |
| Testing Split | 15% |

The dataset includes:

- English alphabet letters A-Z.
- Space.
- Delete.
- Nothing.

The full training dataset is excluded from version control.
Sample test images are included in the repository.

---

## Technologies and Tools

### Programming

- Python 3.12

### Deep Learning

- TensorFlow
- Keras
- CNN
- Transfer Learning

### Computer Vision

- OpenCV
- Scikit-image
- Pillow

### Data Processing and Evaluation

- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn

### Development Environment

- Visual Studio Code
- Google Colab
- Kaggle
- Git
- GitHub
- uv

---

## Project Structure

```text
ASL-Recognition/
│
├── .streamlit/
├── app/
│   └── streamlit_app.py
├── assets/
│   ├── demo/
│   └── poster.png
│
├── data/
│   └── asl_alphabet_test/
│
├── demo/
│   └── video/
│       └── video_ASL.mp4
│
├── docs/
│   ├── ASL To All Languages Presentation-2.pptx
│   ├── Final_Project_DA499.docx
│   └── poster.pdf
│
├── models/
│   └── mobilenet.keras
├── results/
│   └── mobilenet_sample/
├── tests/
│   └── test_inference.py
├── src/
│   ├── __init__.py
│   ├── recover_model.py
│   ├── inference.py
│   ├── smoke_test.py
│   ├── config.py
│   ├── data_loader.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── utils.py
│   └── da499_sura_keelani.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

### Source Code Modules

| File | Responsibility |
|------|----------------|
| `config.py` | Centralized project configuration |
| `data_loader.py` | Dataset loading and preprocessing |
| `models.py` | Deep learning model architectures |
| `train.py` | Model training workflow |
| `evaluate.py` | Model evaluation and performance metrics |
| `predict.py` | Image inference and class prediction |
| `utils.py` | Shared utility functions |
| `recover_model.py` | Reconstruct MobileNet and load archived HDF5 weights |
| `inference.py` | Original BGR preprocessing and prediction/text actions |
| `smoke_test.py` | Evaluate the 28 repository examples |
| `__init__.py` | Python package initialization |
| `da499_sura_keelani.py` | Original academic implementation |

The original academic script is retained for historical reference.
The modular source files represent the refactored implementation.

---

## Usage

Run all commands from the project root directory
with the virtual environment activated.

### 1. Train a Model

```bash
python -m src.train --model cnn
```

To train all five supported models:

```bash
python -m src.train --model all
```

### 2. Evaluate a Model

```bash
python -m src.evaluate --model cnn
```

To evaluate all trained models:

```bash
python -m src.evaluate --model all
```

### 3. Predict an ASL Sign

```bash
python -m src.predict --model mobilenet --image data/asl_alphabet_test/A_test.jpg
```

### Supported Models

- `cnn`
- `vgg16`
- `vgg19`
- `resnet50`
- `mobilenet`

### Requirements for Execution

- The training dataset must be available for training
  and evaluation.
- Trained model weights are required for evaluation
  and prediction.
- GPU acceleration is recommended for full training.
- CPU execution is suitable for development and
  lightweight testing.

### CLI Help

```bash
python -m src.train --help
python -m src.evaluate --help
python -m src.predict --help
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/SURA-Keelani/ASL-Recognition.git
cd ASL-Recognition
```

### 2. Create a Virtual Environment

Python 3.12 is recommended because it was used to test the
refactored development environment.

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Verify Dependencies

```bash
python -m pip check
```

---

## Model Training

The training workflow is implemented in `src/train.py`.

It includes:

- Dataset preparation.
- Model initialization.
- Batch-based training.
- Validation monitoring.
- Training history collection.
- Model saving.

GPU-enabled environments such as Google Colab are recommended
for full-scale training, subject to GPU availability.

---

## Model Evaluation

The evaluation module supports model performance analysis using:

- Accuracy.
- Loss.
- Precision.
- Recall.
- F1-score.
- Classification reports.
- Confusion matrices.

Training and validation metrics can also be used to analyze
model learning behavior.

---

## Prediction Pipeline

```mermaid
flowchart LR
    A[Input Image] --> B[Preprocessing]
    B --> C[Trained Model]
    C --> D[Class Probabilities]
    D --> E[Predicted Label]
    D --> F[Confidence Score]
```

The prediction module processes an input image and returns
a predicted ASL class with its associated confidence score.

Meaningful predictions require trained model weights.

---

## Memory Optimization

The refactored implementation uses TensorFlow data pipelines
and batch-based image loading to reduce the need to store
the entire decoded image dataset in memory.

### Optimization Techniques

- On-demand image loading.
- Batch processing.
- TensorFlow Dataset API.
- Float32 image representation.
- Centralized configuration.
- Modular data preprocessing.

### Local Memory Tests

The following measurements were collected during separate
development smoke tests on a CPU-based Windows machine
with approximately 8 GB of RAM.

| Test | Before | After |
|------|--------|-------|
| CNN Creation | 326.02 MB | 358.10 MB |
| Dataset Creation | 343.98 MB | 372.69 MB |
| Loading Sample Batch | 372.69 MB | 381.25 MB |
| Synthetic CNN Training | 355.88 MB | 431.14 MB |

The synthetic training test used 32 generated samples,
a batch size of 8, and 2 epochs.

These measurements represent process memory snapshots
during small-scale tests, not peak memory consumption
during full-dataset training.

---

## Testing and Validation

The refactored implementation has undergone local development
checks covering:

- Python syntax compilation.
- Module import verification.
- Dependency compatibility.
- CNN architecture initialization.
- Forward-pass testing.
- Label encoding.
- Dataset batch loading.
- Prediction pipeline smoke testing.
- Synthetic training.
- Memory consumption monitoring.

These tests verify basic implementation functionality.
They do not establish final model accuracy.

---

## Model Performance

The original graduation project reported approximately
99.5% test accuracy in its academic poster.

This result belongs to the original academic implementation
and has not yet been independently reproduced using the
refactored training pipeline.

The original implementation also used its test split during
validation, which limits the independence of the reported result.

A new full-scale training and independent evaluation are
required to establish updated performance metrics. The recovered model's 28/28 sample result is separately documented above.

---

## Current Limitations

- Full-dataset retraining has not yet been completed
  for the refactored implementation.
- The recovered MobileNet checkpoint is included; weights for the other four architectures are not included.
- Full-scale training may require additional computational
  resources.
- The current implementation focuses on alphabet-level
  image classification rather than continuous sign language
  translation.
- The local demo composes text from manually confirmed static sign predictions. Voice output and multilingual translation are not implemented in this refactor.
- Training-lineage uncertainty and the small sample set prevent claims of independent accuracy or real-world generalization.

---

## Project Demo

[Watch the Project Demonstration](demo/video/video_ASL.mp4)

---

## Documentation

- [Project Poster](docs/poster.pdf)
- [Final Project Report](docs/Final_Project_DA499.docx)
- [Project Presentation](docs/ASL%20To%20All%20Languages%20Presentation-2.pptx)

---

## Academic Information

| Information | Details |
|-------------|---------|
| University | Yarmouk University |
| Faculty | Information Technology and Computer Sciences |
| Major | Data Science and Artificial Intelligence |
| Project Type | Graduation Project |
| Graduation Project Year | 2024 |

## Contributors

- Sura Keelani
- Ahmed Al-Jarrah
- Sewar Qudah

## Supervisor

Dr. Enas Alikhashashneh

---

## Project Poster

![Project Poster](assets/poster.png)

---

<p align="center">
  Developed with Artificial Intelligence, Computer Vision,
  and a commitment to accessibility.
</p>
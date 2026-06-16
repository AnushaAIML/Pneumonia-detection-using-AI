# 🩺 Pneumonia detection using AI
### Explainable Pneumonia Detection from Chest X-rays using Deep Learning

An end-to-end AI-powered medical imaging system that detects Pneumonia from Chest X-ray images using Transfer Learning with ResNet18, FastAPI backend, Streamlit frontend, and GradCAM-based Explainable AI visualization.

---

# 🚀 Features

- ✅ Pneumonia Detection using Deep Learning
- ✅ Transfer Learning with ResNet18
- ✅ Chest X-ray Image Classification
- ✅ FastAPI Backend for Model Inference
- ✅ Streamlit Interactive Web UI
- ✅ GradCAM Heatmap Visualization
- ✅ Explainable AI (XAI)
- ✅ Real-time Prediction System
- ✅ Confidence Score Generation
- ✅ External Unseen Image Testing

---

# 🧠 Tech Stack

| Category | Technologies |
|---|---|
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Model Architecture | ResNet18 |
| Explainable AI | GradCAM |
| Backend API | FastAPI |
| Frontend UI | Streamlit |
| Evaluation | Scikit-learn |
| Visualization | Matplotlib |

---

# 📂 Project Structure

```bash
pneumonia-detection/
│
├── api/
│   └── main.py
│
├── src/
│   ├── model.py
│   ├── dataset.py
│   ├── train.py
│   ├── inference.py
│   ├── gradcam.py
│   └── evaluate.py
│
├── ui/
│   └── app.py
│
├── model/
│   └── model.pt
│
├── dataset/
│
├── requirements.txt
├── README.md
└── .gitignore
```

# Model Architecture

The project uses a pretrained ResNet18 Convolutional Neural Network.

- Training Enhancements
- Transfer Learning
- Data Augmentation
- Dropout Regularization
- Early Stopping
- Learning Rate Scheduling
- Input Size
  224 × 224 RGB Images

## Model Architecture

The project uses a pretrained **ResNet18 Convolutional Neural Network (CNN)** for binary classification of chest X-ray images.

### Training Enhancements

| Technique                | Purpose                                         |
| ------------------------ | ----------------------------------------------- |
| Transfer Learning        | Leverages pretrained ImageNet weights           |
| Data Augmentation        | Improves generalization and reduces overfitting |
| Dropout Regularization   | Reduces model overfitting                       |
| Early Stopping           | Prevents unnecessary training and overfitting   |
| Learning Rate Scheduling | Improves convergence during training            |

### Input Configuration

| Parameter         | Value             |
| ----------------- | ----------------- |
| Input Size        | 224 × 224         |
| Image Channels    | RGB               |
| Number of Classes | 2                 |
| Classes           | NORMAL, PNEUMONIA |

---

## Model Performance

### Validation Performance

| Metric              | Score      |
| ------------------- | ---------- |
| Validation Accuracy | **93.75%** |

### Test Performance

| Metric    | Score      |
| --------- | ---------- |
| Accuracy  | **85.26%** |
| Precision | **81.17%** |
| Recall    | **99.49%** |
| F1 Score  | **89.40%** |

### Classification Report

| Class     | Precision | Recall | F1-Score |
| --------- | --------- | ------ | -------- |
| NORMAL    | 0.99      | 0.62   | 0.76     |
| PNEUMONIA | 0.81      | 0.99   | 0.89     |

### Confusion Matrix

| Actual / Predicted | NORMAL | PNEUMONIA |
| ------------------ | ------ | --------- |
| NORMAL             | 144    | 90        |
| PNEUMONIA          | 2      | 388       |

---

### Key Observations

* Achieved **93.75% Validation Accuracy** during training.
* Achieved **85.26% Test Accuracy** on unseen chest X-ray images.
* High **Recall (99.49%)** indicates the model successfully identifies most pneumonia cases.
* Grad-CAM visualizations provide explainability by highlighting regions influencing predictions.
* Suitable as an educational demonstration of Explainable AI in medical image analysis.


# ⚙️ Installation

## 1️⃣ Clone Repository

```bash
git clone <your-github-repo-link>
cd pneumonia-detection
```

---

## 2️⃣ Create Virtual Environment

```bash
python -m venv myenv
```

---

## 3️⃣ Activate Environment

### Windows

```bash
myenv\Scripts\activate
```

---

## 4️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🏋️ Model Training

```bash
python -m src.train
```

---

# 🧪 Model Evaluation

```bash
python -m src.evaluate
```

---

# 🚀 Run Backend API

```bash
python -m uvicorn api.main:app --reload
```

---

# 💻 Run Streamlit Frontend

```bash
streamlit run ui/app.py
```

---

# 🔥 GradCAM Explainability

GradCAM heatmaps are used to visualize the important lung regions influencing the model’s prediction, improving interpretability and transparency in medical AI systems.

---

# 📊 Example Output

- Prediction: PNEUMONIA
- Confidence Score: 0.9966
- GradCAM Heatmap Visualization

---

# 🎯 Future Improvements

- Improve model accuracy with larger datasets
- Add Docker deployment
- Deploy on HuggingFace/Render
- Add multi-disease detection
- Add DICOM support
- Add cloud inference pipeline

---

# 👩‍💻 Author

Anusha 

AI/ML Graduate `

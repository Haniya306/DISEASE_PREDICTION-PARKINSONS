# 🧠 Parkinson's Disease Detection Using Machine Learning & Deep Learning

Team mini project (ECE 300, SASTRA Deemed University, 2025). This project detects Parkinson's Disease (PD) using two approaches: classical ML on tabular data, and a CNN on MRI images.

> ⚠️ For research and education only. Not for medical diagnosis.

## 📌 Overview

| Part | Data | Models | Notebook |
|---|---|---|---|
| 1. Tabular ML | CSV with a `Diagnosis` column | Logistic Regression, SVM, Random Forest, Gradient Boosting | `Parkinsons_tabular_ml.ipynb` |
| 2. MRI image classification | MRI images (`PD_new`, `HC_new`) | CNN (TensorFlow/Keras) | `Parkinsons_disease.ipynb` |

## 📈 Results

**Part 1: Tabular ML** (80/20 split, 421 test samples)

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic Regression | 77.67% | 81.49% | 84.50% |
| SVM | 78.38% | 81.69% | 85.61% |
| Random Forest | 91.45% | 94.34% | 92.25% |
| Gradient Boosting | 90.74% | 94.27% | 91.14% |

**Part 2: MRI CNN** (241 images, 192 train / 49 test, 20 epochs)

- Test accuracy: 100% on the held-out split.
- Note: the split is random by image, so slices from the same patient can appear in both train and test. This likely makes the score optimistic. A patient-wise split is planned (see Future Improvements).

## 🛠️ Tech Stack

- Python
- Scikit-learn (Part 1)
- TensorFlow / Keras (Part 2)
- Pandas, NumPy
- OpenCV
- Matplotlib
- Git

## 📊 Workflow

**Part 1:** load CSV, drop ID columns, encode categorical columns, scale features (StandardScaler), 80/20 split, train 4 models, evaluate with accuracy, precision, recall and classification report.

**Part 2:** load .jpg/.png MRI slices, convert to grayscale, resize to 128x128, normalize to 0-1, 80/20 split, train a CNN (3 Conv2D + MaxPooling layers, Dense, Dropout, sigmoid output), evaluate and plot accuracy.

## 📂 Dataset

Data is not included in this repo.

- Tabular CSV: [paste dataset link here]
- MRI images: [paste dataset link here] (PPMI-based scans, access terms apply)

Arrange files like this:

```
data/
├── parkinsons_disease_data.csv
└── Disease_Prediction/
    ├── PD_new/   (Parkinson's images)
    └── HC_new/   (Healthy control images)
```

## ▶️ How to Run

```bash
git clone https://github.com/Haniya306/DISEASE_PREDICTION-PARKINSONS.git
cd DISEASE_PREDICTION-PARKINSONS
pip install -r requirements.txt
```

Then open `Parkinsons_tabular_ml.ipynb` or `Parkinsons_disease.ipynb` in VS Code or Jupyter Notebook and run all cells.

## 🎯 Future Improvements

- Patient-wise train/test split for the MRI model, plus a confusion matrix and F1-score
- Cross-validation and hyperparameter tuning
- Deploy as a web app (Flask/Django)
- Explainable AI (e.g., Grad-CAM for the CNN)

## 👩‍💻 Authors

- Haniya Begum J (this repository)
- Dharshini T G
- Harshini S

## 📞 Contact

Haniya Begum J: [haniyajawahar125@gmail.com] | [LinkedIn](inkedin.com/in/haniya-j-08b0ab319)
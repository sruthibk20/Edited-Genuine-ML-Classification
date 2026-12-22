# Edited vs Genuine Image Classification Using Machine Learning

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-85.45%25-success)
![Classification](https://img.shields.io/badge/Classification-Binary-blue)

A machine learning-based image forgery detection system that
classifies images as Genuine or Edited using Error Level Analysis
(ELA), Local Binary Patterns (LBP), and statistical image features.

## Live Application

- [Live Streamlit Demo](https://image-forensics-sruthi.streamlit.app/)
- [Download Test Dataset](https://github.com/sruthibk20/Edited-Genuine-ML-Classification/raw/main/test_data.csv)

## 1. Problem Statement

With the increasing availability of digital image editing tools,
identifying manipulated images has become an important challenge
in digital image forensics.

This project aims to develop a machine learning-based classification
system that distinguishes genuine images from edited images using
extracted numerical image features.

Five machine learning classification algorithms are implemented
and evaluated on the same dataset using six performance metrics
to identify the most effective classification model.

## 2. Dataset Description

- **Dataset:** CASIA 2.0 Image Tampering Detection Dataset
- **Source:** Kaggle
- **Classification Type:** Binary Classification
- **Total Instances:** 12,614
- **Extracted Features:** 22

[Dataset Source](https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset)

### Class Distribution

| Category | Label | Number of Images |
|---|---:|---:|
| Genuine Images (Au) | 0 | 7,491 |
| Edited Images (Tp) | 1 | 5,123 |
| **Total** | | **12,614** |

The ground-truth masks provided for tampered images are reference
annotations and are not considered additional classification samples.

### Dataset Splitting

The dataset was divided using an 80:20 stratified train-test split
with a random state of 42.

| Dataset | Number of Samples |
|---|---:|
| Training Set | 10,091 |
| Testing Set | 2,523 |
| **Total** | **12,614** |

All 12,614 images were successfully processed without extraction
failures or missing feature values.

## 3. Feature Extraction

A total of 22 numerical features were extracted from each image
using three feature extraction techniques.

### Error Level Analysis (ELA) — 6 Features

ELA captures differences between an image and its recompressed
version, which may reveal compression inconsistencies associated
with image manipulation.

- ELA Mean
- ELA Standard Deviation
- ELA Minimum
- ELA Maximum
- ELA Median
- ELA Variance

### Local Binary Pattern (LBP) — 10 Features

LBP is a texture descriptor used to capture local image patterns.
Ten normalized LBP histogram features were extracted to represent
the texture distribution of each image.

### Statistical Image Features — 6 Features

- Grayscale Mean
- Grayscale Standard Deviation
- Grayscale Entropy
- Red Channel Mean
- Green Channel Mean
- Blue Channel Mean

| Feature Category | Number of Features |
|---|---:|
| ELA Features | 6 |
| LBP Texture Features | 10 |
| Statistical Features | 6 |
| **Total** | **22** |

## 4. Project Workflow

```text
CASIA 2.0 Image Dataset
          |
          v
Image Preprocessing
          |
          v
Feature Extraction (ELA + LBP + Statistics)
          |
          v
Numerical Feature Dataset (CSV)
          |
          v
Stratified Train-Test Split (80:20)
          |
          v
Feature Standardization
          |
          v
Training Five ML Classifiers
          |
          v
Model Evaluation and Comparison
          |
          v
Save Trained Models and Scaler
          |
          v
Streamlit Application and Deployment
```

## 5. Machine Learning Models

Five classification algorithms were implemented using Scikit-learn.

| Algorithm | Description |
|---|---|
| Logistic Regression | Linear classification algorithm used as a baseline model. |
| Decision Tree | Classifies samples using feature-based decision rules. |
| K-Nearest Neighbors (KNN) | Distance-based classification using five nearest neighbors. |
| Gaussian Naive Bayes | Probabilistic classification based on Gaussian feature distributions. |
| Support Vector Machine (SVM) | Nonlinear classification using an RBF kernel. |

### Data Preprocessing

StandardScaler was used to standardize the numerical features.

The scaler was fitted exclusively on the training dataset and
then applied to the testing dataset to prevent preprocessing
data leakage.

The image filename was excluded from the input features to avoid
learning accidental filename patterns rather than image properties.

## 6. Model Performance Comparison

All five models were evaluated using the same held-out test set
containing 2,523 samples.

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8526 | **0.9248** | **0.7837** | 0.8800 | 0.8290 | 0.7038 |
| Decision Tree | 0.7911 | 0.7842 | 0.7408 | 0.7473 | 0.7441 | 0.5676 |
| KNN | 0.8022 | 0.8764 | 0.7256 | 0.8254 | 0.7723 | 0.6026 |
| Gaussian Naive Bayes | 0.7836 | 0.8356 | 0.7236 | 0.7561 | 0.7395 | 0.5550 |
| SVM | **0.8545** | 0.9193 | 0.7760 | **0.9024** | **0.8345** | **0.7124** |

Bold values represent the highest performance achieved for each metric.

## 7. Observations on Model Performance

| ML Model | Performance Observation |
|---|---|
| Logistic Regression | Achieved 85.26% accuracy and recorded the highest AUC and precision, indicating strong discrimination between the two classes. |
| Decision Tree | Achieved 79.11% accuracy. Its performance was comparatively lower than Logistic Regression and SVM, with the lowest recall and AUC among the evaluated models. |
| KNN | Achieved 80.22% accuracy and 82.54% recall. It performed better than Decision Tree and Gaussian Naive Bayes in overall accuracy. |
| Gaussian Naive Bayes | Achieved 78.36% accuracy and recorded the lowest accuracy and MCC among the five classifiers. Dependencies between extracted features may limit the effectiveness of its conditional independence assumption. |
| Support Vector Machine | Achieved the highest accuracy, recall, F1-score and MCC, demonstrating the strongest overall performance on the selected test dataset. |

### Best Performing Model — Support Vector Machine

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 85.45% |
| ROC-AUC | 92% approx. |
| Precision | 77.60% |
| Recall | 90.24% |
| F1 Score | 83.45% |
| MCC | 0.7124 |

Support Vector Machine achieved the best overall performance
on the selected test split, particularly in detecting edited images.

Its recall of 90.24% indicates that it correctly identified
approximately 90 out of every 100 edited images in the test dataset.

Logistic Regression achieved a higher ROC-AUC of 0.9248
and higher precision of 0.7837. Therefore, model selection
may depend on the metric prioritized by the application.

## 8. Evaluation Metrics

The following six metrics were used to evaluate model performance.

| Metric | Description |
|---|---|
| Accuracy | Proportion of correctly classified samples. |
| ROC-AUC | Measures the ability to distinguish between the two classes across classification thresholds. |
| Precision | Proportion of predicted edited images that are actually edited. |
| Recall | Proportion of actual edited images correctly identified. |
| F1 Score | Harmonic mean of precision and recall. |
| MCC | Measures binary classification quality using true positives, true negatives, false positives and false negatives. |

Edited images, represented by label 1, were treated as the
positive class during binary classification evaluation.

## 9. Streamlit Web Application

An interactive web application was developed using Streamlit
and deployed through Streamlit Community Cloud.

### Live Demo

[Open Image Forgery Classification Dashboard](https://image-forensics-sruthi.streamlit.app/)

### Application Features

- Interactive CSV file upload.
- Uploaded dataset preview.
- Selection of five trained machine learning models.
- Dynamic evaluation of six classification metrics.
- Confusion matrix visualization.
- Class-wise classification report.
- Performance comparison of all five classifiers.
- Dark-themed dashboard.
- Input validation for missing feature columns.
- Validation of incorrect class labels.
- Detection of non-numeric feature values.

The selected model's evaluation metrics are calculated dynamically
using the uploaded labelled dataset.

The overall comparison table displays the saved evaluation results
from the original training experiment.

### How to Use the Application

1. Open the live Streamlit application.
2. Download the provided test dataset:
   [test_data.csv](https://github.com/sruthibk20/Edited-Genuine-ML-Classification/raw/main/test_data.csv)
3. Upload the CSV file to the application.
4. Select a machine learning classifier.
5. View the evaluation metrics, confusion matrix and classification report.
6. Compare the performance of all five models.

The provided test dataset contains 2,523 samples with 22 numerical
features and one target label column.

## 10. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data handling and preprocessing |
| NumPy | Numerical computations |
| Scikit-learn | Model training and evaluation |
| Scikit-image | Texture feature extraction using LBP |
| Pillow | Image processing and ELA |
| Joblib | Model serialization |
| Streamlit | Interactive web application |
| Git and GitHub | Version control and source code hosting |
| Streamlit Community Cloud | Cloud deployment |

## 11. Project Structure

```text
Edited-Genuine-ML-Classification/
│
├── app.py
├── count_images.py
├── extract_features.py
├── train_models.py
├── requirements.txt
├── test_data.csv
├── README.md
├── .gitignore
│
├── dataset_features/
│   └── image_features.csv
│
├── models/
│   ├── logistic_regression_model.pkl
│   ├── decision_tree_model.pkl
│   ├── k_nearest_neighbors_model.pkl
│   ├── gaussian_nb_model.pkl
│   ├── svm_model.pkl
│   └── scaler.pkl
│
└── results/
    └── model_comparison.csv
```

## 12. Installation and Local Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/sruthibk20/Edited-Genuine-ML-Classification.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Edited-Genuine-ML-Classification
```

### Step 3: Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The original development environment uses Python 3.14.
Matching the specified dependency versions is recommended
for compatibility with the saved model files.

### Step 4: Run the Streamlit Application

```bash
python -m streamlit run app.py
```

### Step 5: Upload the Test Dataset

Open the local URL displayed in the terminal and upload
the provided `test_data.csv` file.

### Optional: Retrain the Models

The extracted numerical feature dataset is available in
`dataset_features/image_features.csv`.

Run the following command to retrain the five classifiers:

```bash
python train_models.py
```

The original CASIA 2.0 image dataset is not included in the
repository due to its size. To repeat feature extraction,
download the original dataset and update the dataset path
in `extract_features.py`.

## 13. Key Achievements

- Successfully processed 12,614 authentic and tampered images.
- Extracted 22 numerical features using ELA, LBP and statistical techniques.
- Implemented and compared five machine learning classifiers.
- Evaluated all models using six classification metrics.
- Achieved 85.45% test accuracy and 90.24% recall using SVM.
- Developed an interactive machine learning evaluation dashboard.
- Implemented CSV input validation and error handling.
- Deployed the application through Streamlit Community Cloud.

## 14. Limitations

- The current application accepts extracted numerical features
  in CSV format rather than directly accepting image files.
- ELA and LBP features provide useful indicators but cannot
  independently prove image manipulation.
- Results are based on a single stratified train-test split.
- Related authentic and manipulated images may occur across
  training and testing sets.
- Additional source-grouped and independent dataset evaluation
  is required to establish real-world generalization.

## 15. Future Enhancements

- Direct image upload and automatic feature extraction.
- Hyperparameter tuning and cross-validation.
- Deep learning-based image forgery detection.
- Explainable AI for prediction interpretation.
- Evaluation on independent image forgery datasets.
- Localization of manipulated image regions.
- Improved robustness against compression and resizing.

## 16. Conclusion

This project demonstrates the application of traditional machine
learning algorithms to digital image forgery detection.

Numerical features extracted using Error Level Analysis,
Local Binary Patterns and statistical techniques were used
to train and evaluate five classification models.

Support Vector Machine achieved the strongest overall performance
on the selected test dataset, with an accuracy of 85.45%,
recall of 90.24% and MCC of 0.7124.

The deployed Streamlit application provides an accessible platform
for comparing classifiers and evaluating labelled image feature
datasets through an interactive dashboard.

## 17. Acknowledgments

- CASIA 2.0 Image Tampering Detection Dataset creators.
- Kaggle for providing access to the dataset.
- Scikit-learn and Streamlit open-source communities.
- Praveen (GitHub: Praveenksmp06) for collaboration on the
  earlier version of this project.

## GitHub Repository

[Edited-Genuine-ML-Classification](https://github.com/sruthibk20/Edited-Genuine-ML-Classification)
Edited vs Genuine Image Classification Using Machine Learning

1. Problem Statement

Image manipulation has become increasingly common with the availability of digital image editing tools. Identifying whether an image is genuine or has been modified is an important challenge in digital image forensics.

The objective of this project is to develop a Machine Learning-based image classification system that distinguishes between genuine and edited images using numerical image features.

Five Machine Learning classification algorithms are implemented and evaluated on the same dataset. Their performance is compared using Accuracy, AUC, Precision, Recall, F1-score and Matthews Correlation Coefficient (MCC) to identify the best-performing model.

2. Dataset Description

Dataset Name: CASIA 2.0 Image Tampering Detection Dataset

Dataset Source: Kaggle

Dataset Link: https://www.kaggle.com/datasets/divg07/casia-20-image-tampering-detection-dataset

The CASIA 2.0 dataset contains authentic and tampered images used for image forgery detection.

Dataset Details

| Category | Number of Images |
|---|---:|
| Authentic Images (Au) | 7,491 |
| Tampered Images (Tp) | 5,123 |
| Total Images | 12,614 |

Class Labels:

- 0 – Genuine
- 1 – Edited

The dataset contains 12,614 image samples. The ground-truth masks supplied for tampered images are used as reference information and are not counted as additional classification samples.

Dataset Splitting:

The dataset was divided into training and testing sets using an 80:20 stratified split.

| Dataset | Number of Samples |
|---|---:|
| Training Set | 10,091 |
| Testing Set | 2,523 |
| Total | 12,614 |

Feature Extraction:

A total of 22 numerical features were extracted from each image.

1. Error Level Analysis (ELA) Features – 6
- ELA Mean
- ELA Standard Deviation
- ELA Minimum
- ELA Maximum
- ELA Median
- ELA Variance

2. Local Binary Pattern (LBP) Features – 10

Ten LBP histogram features were extracted to represent local image texture patterns.

3. Image Statistical Features – 6
- Grayscale Mean
- Grayscale Standard Deviation
- Grayscale Entropy
- Red Channel Mean
- Green Channel Mean
- Blue Channel Mean

These features are used as inputs to the five Machine Learning classification algorithms.

3. GitHub Repository Link

GitHub Repository: https://github.com/Praveenksmp06/Edited-Genuine-ML-Classification

The repository contains:
- Python source code for feature extraction and model training.
- Streamlit application source code.
- Extracted image feature dataset.
- Five trained Machine Learning model files.
- Saved feature scaler.
- Model performance comparison results.
- Test dataset.
- Requirements file.

4. Models Implemented

Five Machine Learning classification algorithms were implemented using Python and Scikit-learn.
    1. Logistic Regression
        A supervised classification algorithm used as a baseline model for distinguishing between genuine and edited images.

    2. Decision Tree
        A tree-based classification algorithm that makes predictions using feature-based decision rules.

    3. K-Nearest Neighbors (KNN)
        A distance-based algorithm that classifies samples based on their nearest training data points.

    4. Gaussian Naive Bayes
        A probabilistic classification algorithm based on Bayes' theorem and the Gaussian distribution assumption.

    5. Support Vector Machine (SVM)
        A supervised learning algorithm that uses an RBF kernel to classify images by finding an effective decision boundary between the two classes.

    StandardScaler was used for feature scaling. It was fitted on the training data and then applied to the testing data.

5. Model Performance Comparison

All five models were evaluated using the same held-out test dataset containing 2,523 samples.

The following table presents the results obtained for all six evaluation metrics.

| ML Model Name | Accuracy | AUC | Precision | Recall | F1 | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8526 | 0.9248 | 0.7837 | 0.8800 | 0.8290 | 0.7038 |
| Decision Tree | 0.7911 | 0.7842 | 0.7408 | 0.7473 | 0.7441 | 0.5676 |
| KNN | 0.8022 | 0.8764 | 0.7256 | 0.8254 | 0.7723 | 0.6026 |
| Naive Bayes | 0.7836 | 0.8356 | 0.7236 | 0.7561 | 0.7395 | 0.5550 |
| Support Vector Machine | **0.8545** | 0.9193 | 0.7760 | **0.9024** | **0.8345** | **0.7124** |

6. Observations on Model Performance

The following observations were made based on the evaluation results obtained from the selected test dataset.

| ML Model Name | Observation about Model Performance |
|---|---|
| Logistic Regression | Achieved 85.26% accuracy and the highest AUC of 0.9248. It also achieved the highest precision of 0.7837 among the five models. |
| Decision Tree | Achieved 79.11% accuracy. Its performance was comparatively lower across the evaluation metrics on the selected test dataset. |
| KNN | Achieved 80.22% accuracy and 82.54% recall. It performed better than Decision Tree and Naive Bayes in terms of accuracy. |
| Naive Bayes | Achieved 78.36% accuracy, the lowest accuracy among the five implemented models on this test dataset. |
| Support Vector Machine | Achieved the highest accuracy of 85.45%, recall of 90.24%, F1-score of 0.8345 and MCC of 0.7124. It demonstrated the best overall performance based on these metrics. |
| Overall Winner for the Dataset | Support Vector Machine (SVM) was identified as the overall best-performing model for this dataset.|

Its evaluation results were:

- Accuracy: 0.8545 (85.45%)
- AUC: 0.9193 (91.93%)
- Precision: 0.7760 (77.60%)
- Recall: 0.9024 (90.24%)
- F1-score: 0.8345 (83.45%)
- MCC: 0.7124

SVM achieved the highest accuracy, recall, F1-score and MCC among the five implemented algorithms.

However, Logistic Regression achieved a slightly higher AUC and precision. Therefore, the choice of the best model may depend on the evaluation metric considered most important.

7. Evaluation Metrics Used

The following metrics were used to evaluate the classification models:

- Accuracy: Measures the proportion of correctly classified samples.
- AUC: Measures the ability of the model to distinguish between the two classes.
- Precision: Measures the proportion of correctly predicted edited images among all images predicted as edited.
- Recall: Measures the proportion of actual edited images correctly identified by the model.
- F1-score: Represents the harmonic mean of precision and recall.
- MCC: Measures the quality of binary classification by considering true positives, true negatives, false positives and false negatives.

8. Streamlit Web Application

An interactive web application was developed using Streamlit and deployed through Streamlit Community Cloud.

Live Application: https://edited-genuine-ml-classifier.streamlit.app/

Application Features

- Upload a test dataset in CSV format.
- Select any one of the five Machine Learning models.
- View Accuracy, AUC, Precision, Recall, F1-score and MCC.
- View the confusion matrix.
- View the classification report.
- Compare the performance of all five algorithms.
- Validate uploaded CSV files for missing columns, invalid labels and non-numeric feature values.

The selected model's evaluation metrics are calculated using the uploaded labelled test dataset. The comparison table displays the saved results from the model training and evaluation process.

9. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data handling and preprocessing |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning algorithms and evaluation |
| Joblib | Saving and loading trained models |
| Pillow | Image processing |
| Scikit-image | LBP feature extraction |
| Streamlit | Web application development |
| Git and GitHub | Version control and source code hosting |
| Streamlit Community Cloud | Application deployment |

10. Project Structure

```text
Edited-Genuine-ML-Assignment/
│
├── app.py
├── count_images.py
├── extract_features.py
├── train_models.py
├── requirements.txt
├── test_data.csv
├── README.md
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

11. Conclusion

This project demonstrates the use of Machine Learning algorithms for image forgery classification using numerical features extracted from images.

Five classification algorithms were implemented and evaluated using six performance metrics. Among the implemented algorithms, Support Vector Machine achieved the best overall performance on the selected test dataset, with an accuracy of 85.45%.

An interactive Streamlit application was also developed and deployed, allowing users to upload test datasets, select classification models and view their evaluation results.

The project demonstrates the complete workflow of dataset preparation, feature extraction, Machine Learning model development, performance evaluation, GitHub version control and cloud application deployment.

12. Limitations and Future Enhancements

- The current system uses extracted numerical image features rather than direct end-to-end image classification.
- ELA and texture features provide useful indicators but do not independently prove image manipulation.
- Performance on other datasets and real-world images requires further evaluation.
- Future improvements may include deep learning-based feature extraction, additional datasets, explainable AI and more robust image forgery detection techniques.
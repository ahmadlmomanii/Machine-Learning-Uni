# Ensemble Learning for Multiclass Classification

## Project Overview

This project investigates the performance of different optimization
algorithms and ensemble learning techniques for a multiclass
classification problem using the **Dry Bean Dataset**.

Three machine learning models are implemented and evaluated using five
optimization approaches. Their performance is compared using multiple
evaluation metrics, followed by a Hard Voting ensemble experiment.

The main objective is to understand how optimization strategies affect
model performance and whether combining multiple classifiers can improve
classification results.

## Dataset

-   **Dataset:** Dry Bean Dataset
-   **Source:** [Kaggle -- Dry Bean
    Dataset](https://www.kaggle.com/datasets/muratkokludataset/dry-bean-dataset)
-   **Original samples:** 13,611
-   **Features:** 16 numerical features
-   **Target:** `Class`
-   **Number of classes:** 7

The dataset contains measurements extracted from images of dry beans and
is used to classify beans into seven different varieties.

### Data Preprocessing

The preprocessing stage includes:

-   Checking missing values and duplicate records.
-   Removing 68 duplicate rows.
-   Encoding target labels using Label Encoding.
-   Splitting the dataset using stratified sampling.
-   Applying StandardScaler to numerical features.
-   Saving the processed datasets and preprocessing objects for reuse.

**Final dataset size after duplicate removal:** 13,543 samples.

### Dataset Splitting

  Dataset           Samples
  ------------ ------------
  Training            9,750
  Validation          1,084
  Testing             2,709
  **Total**      **13,543**

The validation set is used for model selection and experiment
comparison, while the test set is reserved for final evaluation.

------------------------------------------------------------------------

## Machine Learning Models

Three models were implemented using PyTorch.

### 1. Multinomial Logistic Regression

A linear classification model that uses the Softmax function to estimate
class probabilities and Cross-Entropy Loss for classification.

### 2. Multi-Layer Perceptron (MLP)

A feedforward neural network with the following architecture:

-   Input layer: 16 features
-   Hidden layer 1: 128 neurons + ReLU
-   Dropout: 0.20
-   Hidden layer 2: 64 neurons + ReLU
-   Dropout: 0.20
-   Output layer: 7 classes

### 3. Linear Multiclass Support Vector Machine

A linear multiclass SVM implemented using the Crammer-Singer hinge loss,
with L2 regularization.

------------------------------------------------------------------------

## Optimization Algorithms

Each model was trained and evaluated using five optimization approaches.

  -----------------------------------------------------------------------
  Optimizer                           Description
  ----------------------------------- -----------------------------------
  Full-Batch Gradient Descent         Uses the entire training dataset
                                      for each update.

  Stochastic Gradient Descent (SGD)   Updates model parameters using one
                                      training sample at a time.

  Mini-Batch Gradient Descent         Updates parameters using batches of
                                      128 samples.

  RMSProp                             Uses an adaptive learning rate
                                      based on a moving average of
                                      squared gradients.

  Adam                                Combines adaptive learning rates
                                      with first- and second-moment
                                      estimates.
  -----------------------------------------------------------------------

### Momentum

Momentum was included in the optimization experiments:

-   Full-Batch GD: Momentum = 0.0
-   SGD: Momentum = 0.9
-   Mini-Batch GD: Momentum = 0.9
-   RMSProp: Momentum = 0.0
-   Adam: Uses its built-in first-moment estimate (β₁ = 0.9).

**Note:** The optimization experiments use different training
configurations, including epochs, learning rates, batch sizes, and
momentum settings. Therefore, the comparison represents the recorded
experimental results rather than a fully controlled comparison of
optimizer algorithms.

------------------------------------------------------------------------

## Evaluation Metrics

The following metrics were used:

-   Accuracy
-   Precision
-   Recall
-   Macro F1-Score
-   Confusion Matrix
-   Classification Report

**Macro F1-Score** is particularly important because it calculates the
F1-score independently for each class and gives every class equal
weight.

------------------------------------------------------------------------

## Optimizer Comparison Results

The following table shows the average test performance across the three
models.

  Optimizer         Mean Test Accuracy   Mean Test Macro F1
  --------------- -------------------- --------------------
  Full-Batch GD                 67.97%               67.38%
  SGD                           91.68%               92.79%
  Mini-Batch GD             **91.88%**           **93.05%**
  RMSProp                       91.63%               92.80%
  Adam                          91.67%               92.90%

Mini-Batch Gradient Descent achieved the highest average Test Accuracy
and Macro F1 among the five recorded optimization experiments.

------------------------------------------------------------------------

## Best Individual Model

The best individual model selected through validation-based model
selection was:

**MLP + RMSProp**

  Metric              Test Result
  ----------------- -------------
  Accuracy                 92.14%
  Macro Precision          92.93%
  Macro Recall             93.27%
  Macro F1-Score       **93.09%**

------------------------------------------------------------------------

## Ensemble Learning --- Hard Voting

A Hard Voting ensemble was implemented using the predictions of:

-   Logistic Regression
-   Multi-Layer Perceptron
-   Linear Multiclass SVM

The ensemble selects the class receiving the majority of votes from the
three classifiers.

Since the saved predictions contain class labels rather than class
probabilities, Hard Voting was used instead of Soft Voting.

The ensemble configuration was selected using Validation Macro F1, and
the test set was used only for final evaluation.

### Individual Model vs. Voting Ensemble

  Metric              Best Individual Model   Hard Voting
  ----------------- ----------------------- -------------
  Accuracy                       **92.14%**        91.47%
  Macro Precision                **92.93%**        92.59%
  Macro Recall                   **93.27%**        92.58%
  Macro F1-Score                 **93.09%**        92.57%

### Ensemble Conclusion

The Hard Voting ensemble did not outperform the best individual model.

This demonstrates that ensemble learning does not always guarantee
better performance. The effectiveness of an ensemble depends on the
quality and diversity of its base classifiers.

------------------------------------------------------------------------

## Project Structure

The project is organized into separate Jupyter notebooks, with each
notebook handling a specific stage.

  Notebook   Description
  ---------- -----------------------------------------
  `01`       Data Exploration & Preprocessing
  `02`       Model Architectures & Baseline
  `03`       Full-Batch Gradient Descent
  `04`       Stochastic Gradient Descent
  `05`       Mini-Batch Gradient Descent
  `06`       RMSProp Experiments
  `07`       Adam Optimizer Experiments
  `08`       Optimizer Comparison & Results Analysis
  `09`       Hard Voting Ensemble
  `10`       Final Model & Ensemble Comparison

------------------------------------------------------------------------

## How to Run the Project

The experiments were designed to run on **Kaggle Notebooks**.

### Requirements

-   Python 3
-   PyTorch
-   NumPy
-   Pandas
-   Scikit-learn
-   Matplotlib
-   Seaborn
-   Jupyter Notebook

### Execution Order

1.  Execute Notebook 01 to explore, preprocess, and save the dataset.
2.  Execute Notebook 02 to train and evaluate the baseline models.
3.  Execute Notebooks 03--07 to perform the optimizer experiments.
4.  Execute Notebook 08 to compare the optimization results.
5.  Execute Notebook 09 to build and evaluate the Hard Voting ensemble.
6.  Execute Notebook 10 to generate the final comparison and project
    summary.

**Important:** Each notebook after Notebook 01 may require the output
files of earlier notebooks to be added as Kaggle input sources. Follow
the input-file instructions documented inside each notebook.

------------------------------------------------------------------------

## Technologies Used

-   Python
-   PyTorch
-   NumPy
-   Pandas
-   Scikit-learn
-   Matplotlib
-   Seaborn
-   Kaggle Notebooks

------------------------------------------------------------------------

## Final Conclusion

This project provides an experimental comparison of three multiclass
classification models trained using five optimization approaches.

The results show that:

1.  Mini-Batch Gradient Descent achieved the strongest average
    performance across the three models.
2.  The MLP architecture achieved the best individual test performance
    when trained using RMSProp.
3.  The Hard Voting ensemble did not improve upon the best individual
    model.
4.  Macro F1-Score provided an important evaluation perspective across
    the seven classes.

Overall, the experiments highlight the importance of model architecture,
optimization strategy, validation-based model selection, and careful
evaluation when developing multiclass classification systems.

------------------------------------------------------------------------

## Author

**Machine Learning Course Project**

*Ensemble Learning for Multiclass Classification*

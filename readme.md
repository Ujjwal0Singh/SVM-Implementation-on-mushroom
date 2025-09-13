# Mushroom Classification using Support Vector Machine (SVM)

This project implements a binary classifier to predict whether a mushroom is edible or poisonous based on its physical characteristics. The model uses a Support Vector Machine (SVM) algorithm to learn the patterns from the classic UCI Mushroom Dataset.


## Project Overview

The goal of this project is to build a robust machine learning model that can accurately distinguish between edible ('e') and poisonous ('p') mushrooms using features like cap-shape, odor, gill-attachment, and others. This is a classic binary classification problem with significant real-world implications for foraging and safety.

**Target Variable:** `class` (e = edible, p = poisonous)

## Dataset
*   **Name:** Mushroom Classification Dataset
*   **Link:** [https://archive.ics.uci.edu/ml/datasets/mushroom](https://archive.ics.uci.edu/ml/datasets/mushroom)

**Attributes:**
The dataset contains 22 categorical attributes (plus the target `class`) describing the physical characteristics of over 8,000 mushroom specimens. Key features include:
- `cap-shape`: bell, conical, flat, etc.
- `odor`: almond, anise, pungent, etc.
- `gill-attachment`: attached, descending, etc.
- `population`: abundant, clustered, numerous, etc.
- ...and many more.

The data is provided in a CSV format (`mushrooms.csv`) where all features are categorical letters.


## Prerequisites

Before running this project, ensure you have the following installed:
*   Python 3.8+
*   pip (Python package installer)

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/mushroom-svm-classification.git
    cd mushroom-svm-classification
    ```

2.  **(Recommended) Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## Usage

### Option 1: Run the Jupyter Notebook
The recommended way to understand the data and model development process is through the Jupyter Notebook.
```bash
jupyter notebook notebooks/mushroom_svm_analysis.ipynb

Methodology

    Data Loading & Inspection: Load the dataset and perform initial exploration to understand the features, check for missing values, and examine the class distribution.

    Data Preprocessing:

        Label Encoding: The target variable class is mapped to numerical values (e -> 0, p -> 1).

        Feature Encoding: All categorical features are converted into a numerical format using One-Hot Encoding to create a binary column for each category. This is crucial for SVM which requires numerical input.

        Train-Test Split: The data is split into a training set (80%) and a testing set (20%).

        Feature Scaling: All features are standardized (scaled to have zero mean and unit variance) using StandardScaler. This is a critical step for SVM, as it is sensitive to the scale of the features.

    Model Training: A Support Vector Classifier (SVC) with a Radial Basis Function (RBF) kernel is trained on the processed training data. The hyperparameters (C - regularization and gamma - kernel coefficient) are tuned using GridSearchCV to find the best model.

    Evaluation: The final model is evaluated on the held-out test set using metrics such as Accuracy, Precision, Recall, F1-Score, and a Confusion Matrix.

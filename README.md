# Customer Intelligence — Customer Segmentation Using K-Means

## Project Overview

An end-to-end customer segmentation project that uses unsupervised machine learning to identify customer groups based on demographic and spending characteristics.

The project includes data preprocessing, exploratory data analysis, clustering, model evaluation, customer profiling and an interactive Streamlit dashboard.

## Problem Statement

Businesses need to understand different customer groups to develop targeted marketing strategies. This project applies K-Means clustering to identify meaningful customer segments and propose personalized marketing recommendations.

## Dataset

- Dataset: Mall Customers Dataset
- Source: [Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- Features: Customer ID, Gender, Age, Annual Income and Spending Score.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Plotly
- Streamlit
- Joblib
- Jupyter Notebook

## Project Workflow

1. Data collection
2. Data cleaning and preprocessing
3. Exploratory data analysis
4. Feature selection
5. Feature scaling using StandardScaler
6. Elbow Method
7. Silhouette Analysis
8. K-Means clustering
9. Model evaluation
10. Customer profiling
11. Business recommendations
12. Streamlit application

## Model Evaluation

The clustering model is evaluated using:

- Silhouette Score
- Davies-Bouldin Index
- Calinski-Harabasz Index
- Within-Cluster Sum of Squares (WCSS)

Final evaluation results are available in the project notebook.

## Application Features

- Interactive customer analytics dashboard
- Customer cluster visualization
- Three-dimensional customer analysis
- Dynamic customer filtering
- New customer segment prediction
- Marketing recommendations
- Downloadable CSV reports

## Installation and Usage

Install the required dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

## Business Applications

- Targeted marketing
- Customer relationship management
- Customer loyalty programs
- Personalized promotions
- Customer behaviour analysis

## Limitations

The dataset is relatively small, and spending scores do not represent actual customer revenue. Marketing recommendations require further validation using real business outcomes.

## Internship Details

- Organization: Synent Technologies
- Domain: Data Science
- Task: 6 — Customer Segmentation
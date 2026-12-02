# Personalized E-commerce Recommendation Engine

An end-to-end e-commerce recommendation system built using Python, Machine Learning, Collaborative Filtering, K-Nearest Neighbors (KNN), and Streamlit.

## Project Overview

This project analyzes customer-product interactions to generate personalized product recommendations. It implements item-based and user-based collaborative filtering, combines recommendation results using a hybrid approach, and evaluates recommendation performance using ranking metrics.

## Key Features

- Exploratory Data Analysis (EDA)
- Data preprocessing and validation
- Sparse User-Item Interaction Matrix
- Item-Based Collaborative Filtering
- User-Based Collaborative Filtering
- KNN-based recommendation models
- Hybrid recommendations using Reciprocal Rank Fusion (RRF)
- Similarity calculation and recommendation ranking
- Recommendation evaluation
- Interactive Streamlit dashboard

## Technology Stack

- Python
- Pandas and NumPy
- SciPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Plotly
- Joblib

## Project Structure

```text
Personalized-Ecommerce-Recommendation-Engine/
│
├── dataset/
│   └── processed/
│
├── models/
│   ├── item_knn_model.pkl
│   ├── user_knn_model.pkl
│   ├── user_item_matrix.npz
│   └── recommendation_evaluation_metrics.csv
│
├── notebooks/
│   ├── 01_Dataset_Collection_and_Exploration.ipynb
│   ├── 02_Data_Preprocessing.ipynb
│   ├── 03_User_Item_Matrix.ipynb
│   ├── 04_Item_Based_Collaborative_Filtering.ipynb
│   ├── 05_User_Based_Collaborative_Filtering.ipynb
│   ├── 06_KNN_Recommendation_Testing.ipynb
│   ├── 07_Similarity_Calculation_and_Recommendation_Ranking.ipynb
│   ├── 08_Recommendation_Evaluation.ipynb
│   └── 09_Advanced_Exploratory_Data_Analysis.ipynb
│
├── app.py
├── requirements.txt
└── .gitignore
```

## Recommendation Algorithms

### 1. Item-Based Collaborative Filtering
Recommends products based on similarities between products using customer interaction patterns.

### 2. User-Based Collaborative Filtering
Identifies customers with similar interaction patterns and recommends products based on their preferences.

### 3. Hybrid Recommendation System
Combines item-based and user-based recommendations using Reciprocal Rank Fusion (RRF) to produce a combined ranking.

## Model Evaluation

The models were evaluated using a chronological train-test split and the following metrics:

- Precision@10
- Recall@10
- F1@10
- MAP@10
- NDCG@10

### Evaluation Results

| Metric | Hybrid CF | Item-Based | User-Based |
|---|---:|---:|---:|
| Precision@10 | 0.0180 | 0.0070 | 0.0240 |
| Recall@10 | 0.0592 | 0.0323 | 0.0762 |
| F1@10 | 0.0260 | 0.0105 | 0.0346 |
| MAP@10 | 0.0329 | 0.0166 | 0.0337 |
| NDCG@10 | 0.0469 | 0.0225 | 0.0547 |

User-Based Collaborative Filtering achieved the best results across all five evaluation metrics in the tested evaluation setup.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/krishnachauhan07/Personalized-Ecommerce-Recommendation-Engine.git

cd Personalized-Ecommerce-Recommendation-Engine
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

## Dataset Information

This project uses the Retailrocket e-commerce dataset, containing customer interaction events such as product views, add-to-cart actions, and transactions.

Large raw dataset files and the large processed interaction file are excluded from this GitHub repository because of file-size limitations.

The notebooks that depend on these files require the original datasets to be downloaded and placed in the expected dataset directories before execution.

## Project Outcomes

- Developed multiple collaborative filtering recommendation approaches.
- Implemented KNN-based similarity models.
- Built a hybrid recommendation ranking system.
- Evaluated recommendation quality using ranking metrics.
- Developed an interactive Streamlit dashboard for exploring recommendations and model performance.

## Author

**Krishna Chauhan**

GitHub: https://github.com/krishnachauhan07

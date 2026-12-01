# Technical Documentation
## Customer Segmentation and Business Intelligence System

### 1. Project Overview

This project uses machine learning to group customers according to their age, annual income and spending score. The K-Means clustering algorithm was used to identify customers with similar characteristics.

The project was developed using Python and its machine learning and data analysis libraries.

### 2. Tools and Libraries Used

The following tools and libraries were used:

- Python – Main programming language.
- Pandas – Used for handling and analysing the dataset.
- NumPy – Used for numerical operations.
- Matplotlib and Seaborn – Used for data visualisation.
- Scikit-learn – Used for scaling, K-Means clustering, PCA and model evaluation.
- Streamlit – Used to build the interactive dashboard.
- Joblib – Used to save the trained model and scaler.

### 3. Dataset Description

The Mall Customers dataset was used for this project. It contains 200 customer records and five columns:

- CustomerID
- Gender
- Age
- Annual Income (k$)
- Spending Score (1-100)

### 4. Data Preprocessing

The dataset was loaded using Pandas and examined to understand its structure.

Data exploration was carried out using information about the dataset, descriptive statistics and visualisations.

Three features were selected for clustering:

- Age
- Annual Income
- Spending Score

StandardScaler was applied to scale the selected features before training the model.

### 5. Model Development

The K-Means clustering algorithm was used to group customers with similar characteristics.

Different cluster numbers were tested using the Elbow Method and Silhouette Score.

The Elbow Method suggested approximately four clusters, while the highest Silhouette Score was obtained with six clusters.

Based on the Silhouette Score, six clusters were selected for the final model.

### 6. Dimensionality Reduction

Principal Component Analysis (PCA) was applied to reduce the three selected features to two principal components for visualisation.

The first two components explained approximately 77.57% of the variation in the data.

This made it easier to display and examine the customer groups in a two-dimensional scatter plot.

### 7. Model Results

The final K-Means model divided the 200 customers into six clusters.

The groups showed different patterns in age, annual income and spending score.

A cluster summary was also created to calculate the average characteristics of each group.

### 8. Model Saving

The trained K-Means model and the StandardScaler were saved using Joblib.

The saved files are:

- kmeans_model.pkl
- scaler.pkl

These files can be loaded again when the model is needed without training it from the beginning.

### 9. Dashboard Development

An interactive dashboard was developed using Streamlit.

It contains:

- Customer overview metrics.
- Customer dataset.
- Customer cluster distribution chart.
- Income versus spending scatter plot.
- Customer segment summary.
- Business insights and recommendations.

### 10. Conclusion

The project successfully applied K-Means clustering to group customers based on selected features.

The results can help businesses understand customer behaviour and make better marketing decisions.
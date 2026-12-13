
# Telecom Customer Segmentation Using K-Means Clustering

## 1. Project Overview

This project implements an unsupervised machine learning system 
for telecom customer segmentation using K-Means clustering.

The objective is to identify meaningful customer groups based 
on recharge behavior, internet consumption, calling patterns, 
customer tenure, international roaming usage, and OTT subscriptions.

The identified customer segments can help telecom companies 
develop targeted marketing strategies, personalized recharge 
recommendations, and customer retention programs.

The project uses a synthetic Airtel customer dataset containing 
1,000 customers.

## 2. Project Objectives

- Analyze telecom customer behavior.
- Identify meaningful customer segments using unsupervised learning.
- Determine the optimal number of clusters using the Elbow Method 
  and Silhouette Score.
- Visualize customer clusters using Principal Component Analysis (PCA).
- Perform cluster profiling to understand customer characteristics.
- Recommend personalized marketing strategies for each customer segment.
  [Run the notebook in Google Colab](https://colab.research.google.com/drive/1P-Jf-nSn8lsXqzcD4Vpn6p25maRwllHP?usp=sharing)

## 3. Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming language |
| NumPy | Numerical computation |
| Pandas | Data manipulation and preprocessing |
| Scikit-learn | Machine learning and evaluation |
| Matplotlib | Data visualization |
| K-Means | Customer clustering |
| StandardScaler | Feature standardization |
| PCA | Dimensionality reduction |
| Google Colab | Development environment |

## 4. Dataset Description

The dataset contains 1,000 synthetic telecom customer records 
with six input features used for clustering.

**Dataset:** `airtel.csv`

| Feature | Description |
|---------|-------------|
| Customer_ID | Unique customer identifier |
| Monthly_Recharge | Monthly recharge amount in INR |
| Data_Usage | Monthly internet consumption in GB |
| Calling_Minutes | Monthly calling duration in minutes |
| Tenure | Customer association with the company in months |
| Roaming | International roaming usage (0 or 1) |
| OTT_Subscription | OTT subscription status (0 or 1) |

Customer_ID is excluded from clustering because it does not 
represent customer behavior.

**Note:** This is a synthetic dataset created for educational 
and research purposes, not official Airtel customer data.

## 5. Project Architecture

```mermaid
flowchart TD
    A[Telecom Customer Dataset] --> B[Feature Selection]
    B --> C[Missing Value Imputation]
    C --> D[Feature Standardization]
    D --> E[K-Means Clustering]
    E --> F[Elbow Method]
    E --> G[Silhouette Analysis]
    F --> H[Optimal Cluster Selection]
    G --> H
    H --> I[Final K-Means Model]
    I --> J[Customer Cluster Profiling]
    I --> K[PCA Visualization]
    J --> L[Business Insights]
    K --> L
    L --> M[Targeted Marketing Strategies]
```

## 6. Methodology

### 6.1 Data Preprocessing

- Loaded the customer dataset using Pandas.
- Selected six relevant customer behavior features.
- Handled missing values using median imputation.
- Standardized continuous numerical features using StandardScaler.
- Retained binary roaming and OTT subscription features.

### 6.2 Feature Standardization

K-Means uses Euclidean distance to calculate the similarity 
between customer records.

Feature standardization prevents large-scale numerical features 
from dominating the clustering process.

The standardization formula is:

$$
z = \frac{x-\mu}{\sigma}
$$

Where:

- x represents the original feature value.
- μ represents the feature mean.
- σ represents the standard deviation.

### 6.3 K-Means Clustering

K-Means partitions customers into K clusters by minimizing 
the within-cluster sum of squared distances.

The objective function is:

$$
J = \sum_{j=1}^{K}\sum_{x_i \in C_j}
\|x_i-\mu_j\|^2
$$

Where:

- K is the number of clusters.
- C_j represents the j-th cluster.
- μ_j represents the cluster centroid.
- x_i represents a customer feature vector.

### 6.4 Optimal Number of Clusters

The model was evaluated for K values ranging from 2 to 10.

Two evaluation techniques were used:

#### Elbow Method

The Elbow Method analyzes the Within-Cluster Sum of Squares 
(WCSS) for different values of K.

It helps identify the point beyond which increasing the 
number of clusters provides diminishing improvements.

#### Silhouette Score

The Silhouette Score measures how well a customer fits within 
its assigned cluster compared with neighboring clusters.

$$
s(i)=\frac{b(i)-a(i)}{\max(a(i),b(i))}
$$

Where:

- a(i) is the average distance to customers in the same cluster.
- b(i) is the minimum average distance to another cluster.

The Silhouette Score ranges from -1 to +1.

The final number of clusters was selected by maximizing 
the Silhouette Score.

**Optimal number of clusters: K = 4**

### 6.5 Principal Component Analysis (PCA)

PCA was applied to transform the six-dimensional customer 
feature space into two principal components.

The reduced feature space was used to visualize the customer 
clusters.

PCA was used for visualization rather than training the 
final K-Means model.

## 7. Model Configuration

| Parameter | Value |
|-----------|-------|
| Algorithm | K-Means |
| Number of customers | 1,000 |
| Number of input features | 6 |
| Cluster search range | 2–10 |
| Number of configurations evaluated | 9 |
| Optimal number of clusters | 4 |
| Random state | 42 |
| Number of initializations | 10 |
| PCA components | 2 |
| Feature scaling | StandardScaler |
| Missing value handling | Median imputation |

## 8. Experimental Results

The final K-Means model identified four distinct customer groups.

### Customer Distribution

| Cluster | Customer Segment | Customers | Percentage |
|---------|------------------|-----------|------------|
| 0 | Budget Customers | 400 | 40% |
| 1 | Data Enthusiasts | 300 | 30% |
| 2 | Voice-Centric Customers | 200 | 20% |
| 3 | Premium Customers | 100 | 10% |
| Total | All Customers | 1,000 | 100% |

### Cluster Profiling

| Feature | Budget | Data Enthusiasts | Voice-Centric | Premium |
|---------|--------|------------------|---------------|---------|
| Monthly Recharge (INR) | 198.03 | 401.44 | 292.59 | 1010.73 |
| Data Usage (GB) | 9.77 | 80.30 | 7.99 | 149.88 |
| Calling Minutes | 197.34 | 401.53 | 1209.76 | 899.87 |
| Tenure (Months) | 8.06 | 24.32 | 36.27 | 47.74 |
| Roaming Usage | 0.75% | 5.33% | 2.50% | 73.00% |
| OTT Subscription | 5.25% | 76.00% | 8.00% | 95.00% |

## 9. Customer Segment Analysis

### Cluster 0: Budget Customers

- Represents 40% of the customer base.
- Low monthly recharge amount.
- Low internet and calling usage.
- Relatively short customer tenure.

Recommended strategies:

- Affordable recharge plans.
- Cashback offers.
- Low-cost data packages.

### Cluster 1: Data Enthusiasts

- Represents 30% of the customer base.
- High monthly internet consumption.
- Moderate recharge expenditure.
- High OTT subscription rate.

Recommended strategies:

- High-data recharge plans.
- Unlimited data packages.
- 5G service promotions.
- OTT subscription bundles.

### Cluster 2: Voice-Centric Customers

- Represents 20% of the customer base.
- Highest average calling duration.
- Low internet consumption.
- Relatively long customer tenure.

Recommended strategies:

- Unlimited calling plans.
- Long-validity recharge packages.
- Customer loyalty programs.

### Cluster 3: Premium Customers

- Represents 10% of the customer base.
- Highest monthly recharge expenditure.
- Highest average internet consumption.
- High international roaming and OTT subscription rates.
- Longest average customer tenure.

Recommended strategies:

- Premium postpaid plans.
- International roaming packages.
- Family subscription plans.
- Premium customer support services.

## 10. Business Applications

The proposed customer segmentation system can support:

- Personalized recharge recommendations.
- Targeted marketing campaigns.
- Customer retention strategies.
- Customer loyalty programs.
- Product recommendation systems.
- Customer lifetime value analysis.
- Revenue optimization.
- Cross-selling and upselling opportunities.

The business impact of these strategies can be evaluated 
through controlled A/B testing using conversion rate, 
customer retention, average revenue per user (ARPU), 
and return on investment (ROI).

## 11. Repository Structure

```text
Telecom-Customer-Segmentation/
│
├── airtel.csv
├── Segmentation_k_mean_Clusterring.ipynb
└── README.md
```

## 12. Installation and Execution

### Step 1: Install Dependencies

```bash
pip install numpy pandas matplotlib scikit-learn jupyter
```

### Step 2: Open the Notebook

```bash
jupyter notebook
```

Open:

```text
Segmentation_k_mean_Clusterring.ipynb
```

### Step 3: Load the Dataset

For local execution, update the dataset path:

```python
df = pd.read_csv("airtel.csv")
```

For Google Colab, upload airtel.csv and use:

```python
df = pd.read_csv("/content/airtel.csv")
```

### Step 4: Execute the Notebook

Run all notebook cells to generate:

- Elbow Method plot.
- Silhouette Score plot.
- Optimal number of clusters.
- Customer cluster assignments.
- Cluster profiling statistics.
- Customer distribution.
- PCA-based cluster visualization.

## 13. Key Achievements

- Segmented 1,000 telecom customers using six behavioral features.
- Evaluated nine different cluster configurations.
- Identified four meaningful customer segments using silhouette analysis.
- Implemented PCA-based customer cluster visualization.
- Identified distinct customer spending and usage patterns.
- Developed segment-specific marketing recommendations.

## 14. Limitations

- The dataset is synthetic and may not capture the complexity 
  of real-world telecom customer behavior.
- K-Means is sensitive to outliers and feature scaling.
- K-Means works best with relatively compact clusters.
- Business improvements have not been validated through 
  real-world marketing experiments.
- The exact maximum Silhouette Score is not printed in 
  the current notebook output.

## 15. Future Scope

- Apply the model to large-scale real-world telecom datasets.
- Compare K-Means with DBSCAN, Hierarchical Clustering, 
  and Gaussian Mixture Models.
- Implement Mini-Batch K-Means for large-scale clustering.
- Incorporate customer lifetime value and churn probability.
- Integrate customer segmentation with recommendation systems.
- Develop an interactive customer segmentation dashboard.
- Deploy the clustering pipeline using FastAPI or Streamlit.
- Evaluate marketing effectiveness through A/B testing.

## 16. Conclusion

This project demonstrates the application of unsupervised 
machine learning to telecom customer segmentation.

K-Means clustering, combined with feature standardization, 
Silhouette Analysis, the Elbow Method, and PCA visualization, 
successfully identified four distinct customer groups in 
the synthetic dataset.

The resulting customer profiles provide a foundation for 
personalized marketing, customer retention, and data-driven 
business decision-making.

## 17. Author

**Vinod Kumar Yadav**

M.Tech in Computer Science  
Indian Statistical Institute (ISI), Kolkata

Interests: Data Science, Machine Learning, Deep Learning, 
Generative AI and Large Language Models.


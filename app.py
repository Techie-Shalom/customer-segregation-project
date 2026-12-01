import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Intelligence Dashboard")

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FB;
}

h1 {
    color: #172554;
    font-size: 36px;
}

h2, h3 {
    color: #1E3A5F;
}

div[data-testid="stMetric"] {
    background-color: white;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #DCE3ED;
    box-shadow: 0 2px 8px rgba(0,0,0,0.05);
}

</style>
""", unsafe_allow_html=True)

st.markdown(
    "### Understanding customer behaviour through machine learning"
)

st.caption(
    "Customer Segmentation | K-Means Clustering | Business Intelligence"
)

# Load the segmented customer dataset
df = pd.read_csv("data/segmented_customers.csv")

st.subheader("Customer Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Customers", len(df))

col2.metric("Number of Clusters", df["Cluster"].nunique())

col3.metric(
    "Average Spending Score",
    round(df["Spending Score (1-100)"].mean(), 2)
)


tab1, tab2, tab3 = st.tabs([
    "📋 Customer Data",
    "📊 Cluster Analysis",
    "💡 Business Insights"
])

with tab1:
    st.subheader("Customer Dataset")
    st.dataframe(df.head(10), use_container_width=True)



with tab2:
    st.subheader("Customer Cluster Distribution")

    cluster_counts = df["Cluster"].value_counts().sort_index()
    st.bar_chart(cluster_counts)

    st.subheader("Customer Segments: Income vs Spending")

    fig, ax = plt.subplots(figsize=(10, 6))

    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="viridis",
        s=70,
        ax=ax
    )

    st.pyplot(fig)

    st.subheader("Customer Segment Analysis")

    cluster_summary = df.groupby("Cluster")[
        ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    ].mean().round(2)

    st.dataframe(cluster_summary, use_container_width=True)

with tab3:
    st.subheader("Business Insights and Recommendations")
    st.markdown("""
### Cluster 0: Older Moderate-Spending Customers
- Maintain customer loyalty through personalised rewards.

### Cluster 1: Younger Moderate-Spending Customers
- Use engaging promotions to encourage more purchases.

### Cluster 2: High-Income, Low-Spending Customers
- Introduce premium products and targeted offers.

### Cluster 3: High-Income, High-Spending Customers
- Provide exclusive offers and VIP loyalty benefits.

### Cluster 4: Low-Income, High-Spending Customers
- Offer affordable products and attractive discounts.

### Cluster 5: Low-Income, Low-Spending Customers
- Use budget-friendly promotions to encourage purchases.
""")


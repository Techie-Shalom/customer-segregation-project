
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
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #DCE3ED;
}
</style>
""", unsafe_allow_html=True)

st.markdown("### Understanding customer behaviour through machine learning")
st.caption("Customer Segmentation | K-Means Clustering | Business Intelligence")

# Load dataset
df = pd.read_csv("data/segmented_customers.csv")

# Customer Overview
st.subheader("Customer Overview")

col1, col2, col3, col4, col5 = st.columns(5)

col1.metric("Total Customers", len(df))
col2.metric("Number of Clusters", df["Cluster"].nunique())
col3.metric("Average Age", round(df["Age"].mean(), 1))
col4.metric(
    "Average Income",
    f"${df['Annual Income (k$)'].mean():.1f}k"
)
col5.metric(
    "Average Spending",
    round(df["Spending Score (1-100)"].mean(), 1)
)

st.divider()

# Dashboard Tabs
tab1, tab2, tab3 = st.tabs([
    "📋 Customer Data",
    "📊 Cluster Analysis",
    "💡 Business Insights"
])

# TAB 1: CUSTOMER DATA
with tab1:
    st.subheader("Customer Dataset")
    st.dataframe(df, use_container_width=True)

    st.download_button(
        "Download Customer Data",
        data=df.to_csv(index=False),
        file_name="segmented_customers.csv",
        mime="text/csv"
    )

# TAB 2: CLUSTER ANALYSIS
with tab2:
    st.subheader("Customer Cluster Distribution")

    cluster_counts = df["Cluster"].value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        x=cluster_counts.index,
        y=cluster_counts.values,
        hue=cluster_counts.index,
        palette="viridis",
        legend=False,
        ax=ax
    )
    ax.set_xlabel("Customer Cluster")
    ax.set_ylabel("Number of Customers")
    ax.set_title("Distribution of Customers Across Clusters")
    st.pyplot(fig)
    plt.close(fig)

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

    ax.set_title("Customer Segmentation by Income and Spending")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Customer Segment Profiles")

    cluster_summary = df.groupby("Cluster").agg(
        Customer_Count=("Cluster", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    ).round(2)

    st.dataframe(cluster_summary, use_container_width=True)

# TAB 3: BUSINESS INSIGHTS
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

st.divider()
st.caption("Customer Segmentation System | K-Means Machine Learning Project")


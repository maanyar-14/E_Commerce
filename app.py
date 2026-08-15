import streamlit as st
import pandas as pd
import pickle

st.set_page_config(
    page_title="E-Commerce Recommendation System",
    page_icon="🛍️"
)

st.title("🛍️ E-Commerce Product Recommendation System")
st.write("Get personalized product recommendations based on user ratings.")

# Load dataset
df = pd.read_csv("ecommerce_interactions.csv")

st.success("Dataset loaded successfully!")

# Show dataset information
st.subheader("📊 Dataset")
st.write(df.head())

# Select user
users = df["user"].unique()

selected_user = st.selectbox(
    "Select a user:",
    users
)

# Recommendations
st.subheader("🛍️ Recommended Products")

user_data = df[df["user"] == selected_user]

recommendations = (
    user_data
    .sort_values("rating", ascending=False)
    .head(5)
)

if len(recommendations) > 0:

    for _, row in recommendations.iterrows():
        st.write(
            f"🛍️ **{row['product']}** — Rating: ⭐ {row['rating']}"
        )

else:
    st.warning("No recommendations available.")
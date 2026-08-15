import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, ndcg_score
from sklearn.decomposition import TruncatedSVD
import pickle


# ============================================================
# E-COMMERCE PRODUCT RECOMMENDATION SYSTEM
# ============================================================

print("=" * 60)
print("E-Commerce Product Recommendation System")
print("=" * 60)


# ------------------------------------------------------------
# 1. CREATE SAMPLE E-COMMERCE USER-PRODUCT DATA
# ------------------------------------------------------------

np.random.seed(42)

users = [f"User_{i}" for i in range(1, 101)]
products = [f"Product_{i}" for i in range(1, 51)]

data = []

for user in users:
    # Each user interacts with 8-15 products
    number_of_products = np.random.randint(8, 16)

    selected_products = np.random.choice(
        products,
        size=number_of_products,
        replace=False
    )

    for product in selected_products:
        rating = np.random.randint(1, 6)

        data.append({
            "user": user,
            "product": product,
            "rating": rating
        })


df = pd.DataFrame(data)

print("\nDataset created successfully!")
print(f"Number of interactions: {len(df)}")
print(f"Number of users: {df['user'].nunique()}")
print(f"Number of products: {df['product'].nunique()}")

print("\nFirst 5 records:")
print(df.head())


# ------------------------------------------------------------
# 2. CREATE USER-PRODUCT MATRIX
# ------------------------------------------------------------

user_product_matrix = df.pivot_table(
    index="user",
    columns="product",
    values="rating",
    fill_value=0
)

print("\nUser-Product Matrix:")
print(user_product_matrix.shape)


# ------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ------------------------------------------------------------

train_df, test_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)

train_matrix = train_df.pivot_table(
    index="user",
    columns="product",
    values="rating",
    fill_value=0
)

# Make sure all products are represented
train_matrix = train_matrix.reindex(
    columns=products,
    fill_value=0
)

print("\nTraining interactions:", len(train_df))
print("Testing interactions:", len(test_df))


# ------------------------------------------------------------
# 4. MATRIX FACTORIZATION USING SVD
# ------------------------------------------------------------

print("\nTraining recommendation model...")

n_components = min(
    10,
    train_matrix.shape[0] - 1,
    train_matrix.shape[1] - 1
)

svd = TruncatedSVD(
    n_components=n_components,
    random_state=42
)

user_features = svd.fit_transform(train_matrix)

product_features = svd.components_

predicted_matrix = np.dot(
    user_features,
    product_features
)

predicted_df = pd.DataFrame(
    predicted_matrix,
    index=train_matrix.index,
    columns=train_matrix.columns
)

print("Model training completed!")


# ------------------------------------------------------------
# 5. RECOMMENDATION FUNCTION
# ------------------------------------------------------------

def recommend_products(user_id, top_n=5):

    if user_id not in predicted_df.index:
        return pd.DataFrame()

    scores = predicted_df.loc[user_id].copy()

    # Products already interacted with
    already_seen = train_matrix.loc[user_id]

    scores[already_seen > 0] = -np.inf

    recommendations = (
        scores
        .sort_values(ascending=False)
        .head(top_n)
    )

    result = pd.DataFrame({
        "Product": recommendations.index,
        "Recommendation Score": recommendations.values
    })

    return result


# ------------------------------------------------------------
# 6. TEST RECOMMENDATIONS
# ------------------------------------------------------------

print("\n" + "=" * 60)
print("SAMPLE PRODUCT RECOMMENDATIONS")
print("=" * 60)

sample_user = "User_1"

recommendations = recommend_products(
    sample_user,
    top_n=5
)

print(f"\nRecommendations for {sample_user}:")
print(recommendations)


# ------------------------------------------------------------
# 7. EVALUATION
# ------------------------------------------------------------

def evaluate_model(k=5):

    precisions = []
    recalls = []
    ndcgs = []

    for user in test_df["user"].unique():

        if user not in predicted_df.index:
            continue

        actual_products = set(
            test_df[
                test_df["user"] == user
            ]["product"]
        )

        if len(actual_products) == 0:
            continue

        scores = predicted_df.loc[user].copy()

        already_seen = train_matrix.loc[user]

        scores[already_seen > 0] = -np.inf

        recommended_products = (
            scores
            .sort_values(ascending=False)
            .head(k)
            .index
            .tolist()
        )

        # Precision and recall
        y_true = [
            1 if product in actual_products else 0
            for product in products
        ]

        y_pred = [
            1 if product in recommended_products else 0
            for product in products
        ]

        precisions.append(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        )

        recalls.append(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        )

        # NDCG
        true_relevance = np.array(
            [[
                1 if product in actual_products else 0
                for product in products
            ]]
        )

        predicted_relevance = np.array(
            [[
                scores.get(product, -np.inf)
                for product in products
            ]]
        )

        # Replace infinity for metric calculation
        predicted_relevance[
            ~np.isfinite(predicted_relevance)
        ] = -1e9

        ndcg = ndcg_score(
            true_relevance,
            predicted_relevance
        )

        ndcgs.append(ndcg)

    return (
        np.mean(precisions),
        np.mean(recalls),
        np.mean(ndcgs)
    )


precision, recall, ndcg = evaluate_model(k=5)


print("\n" + "=" * 60)
print("MODEL EVALUATION")
print("=" * 60)

print(f"Precision@5 : {precision:.4f}")
print(f"Recall@5    : {recall:.4f}")
print(f"NDCG@5      : {ndcg:.4f}")


# ------------------------------------------------------------
# 8. SAVE MODEL
# ------------------------------------------------------------

model_data = {
    "svd": svd,
    "train_matrix": train_matrix,
    "predicted_df": predicted_df,
    "products": products
}

with open(
    "recommendation_model.pkl",
    "wb"
) as file:

    pickle.dump(
        model_data,
        file
    )


print("\nModel saved as: recommendation_model.pkl")


# ------------------------------------------------------------
# 9. SAVE DATASET
# ------------------------------------------------------------

df.to_csv(
    "ecommerce_interactions.csv",
    index=False
)

print("Dataset saved as: ecommerce_interactions.csv")


print("\n" + "=" * 60)
print("Recommendation System Completed Successfully!")
print("=" * 60)
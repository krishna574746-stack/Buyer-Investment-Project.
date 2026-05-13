"""ML models: clustering + prediction for Parcl AI."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.model_selection import train_test_split
import streamlit as st


SEGMENT_LABELS = {
    0: "First-Time Buyers",
    1: "Global Investors",
    2: "Corporate Buyers",
    3: "Luxury Investors",
    4: "Loan-Dependent Buyers",
}

SEGMENT_COLORS = {
    "First-Time Buyers":    "#00d4ff",
    "Global Investors":     "#a855f7",
    "Corporate Buyers":     "#f59e0b",
    "Luxury Investors":     "#ec4899",
    "Loan-Dependent Buyers":"#10b981",
}


def prepare_features(df: pd.DataFrame):
    """Return numeric feature matrix from clients df."""
    cat_cols = ["gender", "country", "region", "acquisition_purpose",
                "referral_channel", "client_type"]
    encoders = {}
    df2 = df.copy()
    for col in cat_cols:
        le = LabelEncoder()
        df2[col + "_enc"] = le.fit_transform(df2[col].astype(str))
        encoders[col] = le

    feature_cols = [c + "_enc" for c in cat_cols] + [
        "age", "satisfaction_score", "loan_applied_bin", "is_investment"
    ]
    X = df2[feature_cols].fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, feature_cols, scaler, encoders, df2


@st.cache_data
def run_clustering(df: pd.DataFrame, n_clusters: int = 5):
    X_scaled, feature_cols, scaler, encoders, df2 = prepare_features(df)

    # PCA
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    # KMeans
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)

    # Metrics
    sil = silhouette_score(X_scaled, labels)
    db  = davies_bouldin_score(X_scaled, labels)
    ch  = calinski_harabasz_score(X_scaled, labels)

    df2 = df2.copy()
    df2["cluster"] = labels
    df2["segment"] = df2["cluster"].map(SEGMENT_LABELS)
    df2["pca_x"] = X_pca[:, 0]
    df2["pca_y"] = X_pca[:, 1]
    df2["pca_z"] = X_pca[:, 2]

    return df2, km, pca, scaler, encoders, {
        "silhouette": sil,
        "davies_bouldin": db,
        "calinski_harabasz": ch,
        "n_clusters": n_clusters,
        "explained_variance": pca.explained_variance_ratio_.tolist(),
    }


@st.cache_data
def elbow_analysis(df: pd.DataFrame, max_k: int = 10):
    X_scaled, *_ = prepare_features(df)
    inertias, sil_scores = [], []
    K = range(2, max_k + 1)
    for k in K:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbl = km.fit_predict(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, lbl))
    return list(K), inertias, sil_scores


@st.cache_data
def train_segment_predictor(df_clustered: pd.DataFrame):
    """Train RF to predict segment from raw features."""
    cat_cols = ["gender", "country", "region", "acquisition_purpose",
                "referral_channel", "client_type"]
    df2 = df_clustered.copy()
    for col in cat_cols:
        le = LabelEncoder()
        df2[col + "_enc"] = le.fit_transform(df2[col].astype(str))

    feature_cols = [c + "_enc" for c in cat_cols] + [
        "age", "satisfaction_score", "loan_applied_bin", "is_investment"
    ]
    X = df2[feature_cols].fillna(0)
    y = df2["cluster"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    acc = rf.score(X_test, y_test)
    fi = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    return rf, fi, acc, feature_cols


def predict_single(rf, feature_cols, encoders, input_dict, n_clusters=5):
    """Predict segment for a single user input dict."""
    row = {}
    cat_cols = ["gender", "country", "region", "acquisition_purpose",
                "referral_channel", "client_type"]
    for col in cat_cols:
        le = encoders.get(col)
        val = input_dict.get(col, "Unknown")
        try:
            row[col + "_enc"] = le.transform([val])[0]
        except:
            row[col + "_enc"] = 0
    row["age"] = input_dict.get("age", 35)
    row["satisfaction_score"] = input_dict.get("satisfaction_score", 3)
    row["loan_applied_bin"] = 1 if input_dict.get("loan_applied") == "Yes" else 0
    row["is_investment"] = 1 if input_dict.get("acquisition_purpose") == "Investment" else 0

    X = pd.DataFrame([row])[feature_cols]
    proba = rf.predict_proba(X)[0]
    pred = int(np.argmax(proba))
    return pred, proba

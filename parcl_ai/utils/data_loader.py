"""Data loading and preprocessing utilities for Parcl AI."""

import pandas as pd
import numpy as np
from datetime import datetime
import streamlit as st


@st.cache_data
def load_clients(path="data/clients.csv"):
    df = pd.read_csv(path)
    # Parse age
    def parse_dob(d):
        for fmt in ("%m-%d-%Y", "%m/%d/%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(str(d).strip(), fmt)
            except:
                pass
        return None

    df["dob_parsed"] = df["date_of_birth"].apply(parse_dob)
    ref_date = datetime(2024, 1, 1)
    df["age"] = df["dob_parsed"].apply(
        lambda d: (ref_date - d).days // 365 if d else np.nan
    )
    df["age"] = df["age"].fillna(df["age"].median())
    df["loan_applied_bin"] = (df["loan_applied"] == "Yes").astype(int)
    df["is_investment"] = (df["acquisition_purpose"] == "Investment").astype(int)
    df["is_corporate"] = (df["client_type"] == "Corporate").astype(int)
    return df


@st.cache_data
def load_properties(path="data/properties.csv"):
    df = pd.read_csv(path)
    df["sale_price_num"] = (
        df["sale_price"]
        .str.replace("[$,]", "", regex=True)
        .astype(float)
    )
    df["transaction_date"] = pd.to_datetime(
        df["transaction_date"], errors="coerce"
    )
    df["month"] = df["transaction_date"].dt.to_period("M").astype(str)
    df["price_per_sqft"] = df["sale_price_num"] / df["floor_area_sqft"]
    return df


@st.cache_data
def merge_data(clients_path="data/clients.csv", props_path="data/properties.csv"):
    clients = load_clients(clients_path)
    props = load_properties(props_path)
    merged = props.merge(
        clients, left_on="client_ref", right_on="client_id", how="left"
    )
    return merged, clients, props

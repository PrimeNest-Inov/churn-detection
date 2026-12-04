import numpy as np
import pandas as pd

FEATURE_COLUMNS = [
    "active_days",
    "total_secs_sum",
    "total_secs_mean",
    "total_unique_songs",
    "num_25_sum",
    "num_100_sum",
    "days_since_last_active",
    "skip_ratio",
    "completion_ratio",
    "is_ghost",
    "cancel_count",
    "avg_discount",
    "num_transactions",
    "last_auto_renew",
    "days_to_expire",
    "no_transactions",
]
MISSING_RECENCY_DAYS = 31.0
DEFAULT_REF_DATE = "2017-03-31"


def build_features(
    users_df: pd.DataFrame,
    logs_df: pd.DataFrame,
    transactions_df: pd.DataFrame,
    ref_date: str = DEFAULT_REF_DATE,
) -> pd.DataFrame:
    """Build the 16-column churn feature matrix aligned with users_df['msno']."""
    ref_ts = pd.Timestamp(ref_date)
    ref_int = int(ref_ts.strftime("%Y%m%d"))
    base = users_df[["msno"]].copy()

    # Filter and aggregate user logs
    logs = logs_df[(logs_df["date"] <= ref_int) & (logs_df["msno"].isin(base["msno"]))]
    user_features = (
        logs.groupby("msno")
        .agg(
            active_days=("date", "count"),
            last_active_raw=("date", "max"),
            total_secs_sum=("total_secs", "sum"),
            total_secs_mean=("total_secs", "mean"),
            total_unique_songs=("num_unq", "sum"),
            num_25_sum=("num_25", "sum"),
            num_100_sum=("num_100", "sum"),
        )
        .reset_index()
    )

    # Calculate recency and behavioral ratios
    last_active_date = pd.to_datetime(
        user_features["last_active_raw"].astype(str), format="%Y%m%d"
    )
    user_features["days_since_last_active"] = (ref_ts - last_active_date).dt.days
    total_songs = user_features["num_25_sum"] + user_features["num_100_sum"]
    user_features["skip_ratio"] = np.where(
        total_songs > 0, user_features["num_25_sum"] / total_songs, 0.0
    )
    user_features["completion_ratio"] = np.where(
        total_songs > 0, user_features["num_100_sum"] / total_songs, 0.0
    )

    # Left join user log features and handle ghost users
    fm = base.merge(user_features, on="msno", how="left")
    fm["is_ghost"] = fm["active_days"].isna().astype(int)
    fm["days_since_last_active"] = fm["days_since_last_active"].fillna(
        MISSING_RECENCY_DAYS
    )

    zero_log_cols = [
        "active_days",
        "total_secs_sum",
        "total_secs_mean",
        "total_unique_songs",
        "num_25_sum",
        "num_100_sum",
        "skip_ratio",
        "completion_ratio",
    ]

    fm[zero_log_cols] = fm[zero_log_cols].fillna(0.0)

    # Filtering transactions (leakage prevention) & sorting chronologically
    trans = transactions_df[
        (transactions_df["transaction_date"] <= ref_int)
        & (transactions_df["msno"].isin(base["msno"]))
    ].copy()

    for col in ["transaction_date", "membership_expire_date"]:
        trans[col] = pd.to_datetime(trans[col].astype(str), format="%Y%m%d")

    trans = trans.sort_values(["msno", "transaction_date", "membership_expire_date"])
    trans["discount"] = trans["plan_list_price"] - trans["actual_amount_paid"]

    # Aggregate transaction features and compute days_to_expire
    trans_feats = (
        trans.groupby("msno")
        .agg(
            cancel_count=("is_cancel", "sum"),
            avg_discount=("discount", "mean"),
            num_transactions=("transaction_date", "count"),
            last_auto_renew=("is_auto_renew", "last"),
            last_expire=("membership_expire_date", "last"),
        )
        .reset_index()
    )

    trans_feats["days_to_expire"] = (trans_feats["last_expire"] - ref_ts).dt.days
    trans_feats = trans_feats.drop(columns=["last_expire"])

    # Left join transaction features, flag users with no transactions, and return
    fm = fm.merge(trans_feats, on="msno", how="left")
    fm["no_transactions"] = fm["num_transactions"].isna().astype(int)

    const_zero = ["cancel_count", "num_transactions", "avg_discount", "last_auto_renew"]
    fm[const_zero] = fm[const_zero].fillna(0)
    fm["last_auto_renew"] = fm["last_auto_renew"].astype(int)

    return fm[["msno", *FEATURE_COLUMNS]]

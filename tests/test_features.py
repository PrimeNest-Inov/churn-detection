from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from churn_ml.features import FEATURE_COLUMNS, build_features


def _make_sample_data():
    users_df = pd.DataFrame({"msno": ["u1", "u2", "u3"]})

    logs_df = pd.DataFrame(
        {
            "msno": ["u1", "u1", "u1", "u3", "extra_user"],
            "date": [20170310, 20170325, 20170401, 20170320, 20170315],
            "total_secs": [300.0, 600.0, 999.0, 100.0, 500.0],
            "num_unq": [5, 8, 99, 1, 10],
            "num_25": [2, 1, 50, 0, 3],
            "num_100": [3, 7, 50, 0, 5],
        }
    )

    transactions_df = pd.DataFrame(
        {
            "msno": ["u1", "u1", "u1", "u2"],
            "transaction_date": [20170201, 20170301, 20170405, 20170315],
            "membership_expire_date": [20170301, 20170415, 20170515, 20170410],
            "plan_list_price": [149, 149, 149, 99],
            "actual_amount_paid": [149, 100, 149, 99],
            "is_cancel": [0, 0, 1, 1],
            "is_auto_renew": [1, 0, 1, 0],
        }
    )
    return users_df, logs_df, transactions_df


def test_output_columns_and_order():
    users_df, logs_df, transactions_df = _make_sample_data()
    result = build_features(users_df, logs_df, transactions_df)

    assert list(result.columns) == ["msno", *FEATURE_COLUMNS]
    assert list(result["msno"]) == ["u1", "u2", "u3"]


def test_active_user_and_leakage_cutoff():
    users_df, logs_df, transactions_df = _make_sample_data()
    result = build_features(users_df, logs_df, transactions_df).set_index("msno")
    u1 = result.loc["u1"]

    # Log features (ignore 20170401 row since date > ref_date 2017-03-31)
    assert u1["active_days"] == 2
    assert u1["total_secs_sum"] == pytest.approx(900.0)
    assert u1["total_secs_mean"] == pytest.approx(450.0)
    assert u1["total_unique_songs"] == 13
    assert u1["days_since_last_active"] == 6
    assert u1["skip_ratio"] == pytest.approx(3 / 13)
    assert u1["completion_ratio"] == pytest.approx(10 / 13)
    assert u1["is_ghost"] == 0

    # Transaction features (ignore 20170405 row since transaction_date > ref_date)
    assert u1["num_transactions"] == 2
    assert u1["cancel_count"] == 0
    assert u1["avg_discount"] == pytest.approx(24.5)
    assert u1["last_auto_renew"] == 0
    assert u1["days_to_expire"] == 15
    assert u1["no_transactions"] == 0


def test_ghost_user_imputation():
    users_df, logs_df, transactions_df = _make_sample_data()
    result = build_features(users_df, logs_df, transactions_df).set_index("msno")
    u2 = result.loc["u2"]

    assert u2["is_ghost"] == 1
    assert u2["days_since_last_active"] == pytest.approx(31.0)

    for col in [
        "active_days",
        "total_secs_sum",
        "total_secs_mean",
        "total_unique_songs",
        "num_25_sum",
        "num_100_sum",
        "skip_ratio",
        "completion_ratio",
    ]:
        assert u2[col] == 0.0


def test_no_transaction_user_keeps_days_to_expire_nan():
    users_df, logs_df, transactions_df = _make_sample_data()
    result = build_features(users_df, logs_df, transactions_df).set_index("msno")
    u3 = result.loc["u3"]

    assert u3["no_transactions"] == 1
    assert u3["cancel_count"] == 0
    assert u3["num_transactions"] == 0
    assert u3["avg_discount"] == pytest.approx(0.0)
    assert u3["last_auto_renew"] == 0
    assert pd.isna(u3["days_to_expire"])
    # Zero-division guard when num_25 == 0 and num_100 == 0
    assert u3["skip_ratio"] == pytest.approx(0.0)
    assert u3["completion_ratio"] == pytest.approx(0.0)


def test_same_date_transaction_tie_break():
    users_df = pd.DataFrame({"msno": ["u_tie"]})
    logs_df = pd.DataFrame(
        columns=["msno", "date", "total_secs", "num_unq", "num_25", "num_100"]
    )
    # Later membership_expire_date comes first in input to verify sorting tie-break
    transactions_df = pd.DataFrame(
        {
            "msno": ["u_tie", "u_tie"],
            "transaction_date": [20170301, 20170301],
            "membership_expire_date": [20170425, 20170410],
            "plan_list_price": [149, 149],
            "actual_amount_paid": [149, 149],
            "is_cancel": [0, 0],
            "is_auto_renew": [0, 1],
        }
    )

    result = build_features(users_df, logs_df, transactions_df).set_index("msno")
    row = result.loc["u_tie"]

    assert row["last_auto_renew"] == 0
    assert row["days_to_expire"] == 25


def test_empty_transactions_df():
    users_df = pd.DataFrame({"msno": ["u_empty"]})
    logs_df = pd.DataFrame(
        columns=["msno", "date", "total_secs", "num_unq", "num_25", "num_100"]
    )
    transactions_df = pd.DataFrame(
        columns=[
            "msno",
            "transaction_date",
            "membership_expire_date",
            "plan_list_price",
            "actual_amount_paid",
            "is_cancel",
            "is_auto_renew",
        ]
    )

    result = build_features(users_df, logs_df, transactions_df).set_index("msno")
    row = result.loc["u_empty"]

    assert list(result.columns) == FEATURE_COLUMNS
    assert row["no_transactions"] == 1
    assert row["num_transactions"] == 0
    assert row["cancel_count"] == 0
    assert row["avg_discount"] == pytest.approx(0.0)
    assert row["last_auto_renew"] == 0
    assert pd.isna(row["days_to_expire"])


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REF_PATH = DATA_DIR / "processed" / "x_test_ref.csv"
RAW_FILES = [
    DATA_DIR / "train_v2.csv",
    DATA_DIR / "processed" / "sampled_logs.csv",
    DATA_DIR / "transactions_v2.csv",
]


@pytest.mark.skipif(
    not (REF_PATH.exists() and all(p.exists() for p in RAW_FILES)),
    reason="Local raw/reference data files not present (skipped in CI)",
)
def test_notebook_parity_with_x_test_ref():
    from sklearn.model_selection import train_test_split

    train_df = pd.read_csv(DATA_DIR / "train_v2.csv")
    logs_df = pd.read_csv(DATA_DIR / "processed" / "sampled_logs.csv")
    trans_df = pd.read_csv(DATA_DIR / "transactions_v2.csv")

    sample_df, _ = train_test_split(
        train_df, train_size=50000, stratify=train_df["is_churn"], random_state=42
    )

    fm = build_features(sample_df, logs_df, trans_df)

    _, x_test = train_test_split(
        fm[FEATURE_COLUMNS],
        stratify=sample_df["is_churn"],
        test_size=0.2,
        random_state=42,
    )

    ref_df = pd.read_csv(REF_PATH)
    actual_df = x_test.iloc[: len(ref_df)].reset_index(drop=True)

    pd.testing.assert_frame_equal(actual_df, ref_df, check_dtype=False)


def _build_notebook_fm(sample_df, sampled_logs, trans):
    """Exact Section 3 + Section 5 feature logic from start.ipynb."""
    user_features = (
        sampled_logs.groupby("msno")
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
    user_features["last_active_date"] = pd.to_datetime(
        user_features["last_active_raw"].astype(str), format="%Y%m%d"
    )
    ref_date = pd.to_datetime("20170331", format="%Y%m%d")
    user_features["days_since_last_active"] = (
        ref_date - user_features["last_active_date"]
    ).dt.days
    user_features.drop(columns=["last_active_raw", "last_active_date"], inplace=True)

    total_songs = user_features["num_25_sum"] + user_features["num_100_sum"]
    user_features["skip_ratio"] = np.where(
        total_songs > 0, user_features["num_25_sum"] / total_songs, 0.0
    )
    user_features["completion_ratio"] = np.where(
        total_songs > 0, user_features["num_100_sum"] / total_songs, 0.0
    )

    feature_matrix = sample_df.merge(user_features, on="msno", how="left")
    feature_matrix["is_ghost"] = feature_matrix["active_days"].isna().astype(int)
    feature_matrix["days_since_last_active"] = feature_matrix[
        "days_since_last_active"
    ].fillna(31.0)
    zero_impute_cols = [
        "active_days",
        "total_secs_sum",
        "total_secs_mean",
        "total_unique_songs",
        "num_25_sum",
        "num_100_sum",
        "skip_ratio",
        "completion_ratio",
    ]
    feature_matrix[zero_impute_cols] = feature_matrix[zero_impute_cols].fillna(0.0)

    cutoff = 20170401
    ref_ts = pd.Timestamp("2017-03-31")
    trans = trans[trans["transaction_date"] < cutoff]
    trans = trans[trans["msno"].isin(feature_matrix["msno"])].copy()
    for col in ["transaction_date", "membership_expire_date"]:
        trans[col] = pd.to_datetime(trans[col].astype(str), format="%Y%m%d")
    trans = trans.sort_values(["msno", "transaction_date", "membership_expire_date"])
    trans["discount"] = trans["plan_list_price"] - trans["actual_amount_paid"]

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
    trans_feats = trans_feats.drop(columns="last_expire")

    fm = feature_matrix.merge(trans_feats, on="msno", how="left")
    fm["no_transactions"] = fm["num_transactions"].isna().astype(int)
    const_zero = ["cancel_count", "num_transactions", "avg_discount", "last_auto_renew"]
    fm[const_zero] = fm[const_zero].fillna(0)
    fm["last_auto_renew"] = fm["last_auto_renew"].astype(int)
    return fm[["msno", *FEATURE_COLUMNS]]


@pytest.mark.skipif(
    not all(p.exists() for p in RAW_FILES),
    reason="Local raw data files not present (skipped in CI)",
)
def test_notebook_parity_full_50k_fm():
    from sklearn.model_selection import train_test_split

    train_df = pd.read_csv(DATA_DIR / "train_v2.csv")
    logs_df = pd.read_csv(DATA_DIR / "processed" / "sampled_logs.csv")
    trans_df = pd.read_csv(DATA_DIR / "transactions_v2.csv")

    sample_df, _ = train_test_split(
        train_df, train_size=50000, stratify=train_df["is_churn"], random_state=42
    )

    actual_fm = build_features(sample_df, logs_df, trans_df)
    notebook_fm = _build_notebook_fm(sample_df, logs_df, trans_df)

    assert len(actual_fm) == 50000
    pd.testing.assert_frame_equal(actual_fm, notebook_fm, check_dtype=False)

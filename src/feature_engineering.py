# src/feature_engineering.py
import re
import numpy as np
import pandas as pd
from typing import Optional
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

TENURE_MAPPING = {
    "D 3-6 month": 3,
    "E 6-9 month": 6,
    "F 9-12 month": 9,
    "G 12-15 month": 12,
    "H 15-18 month": 15,
    "I 18-21 month": 18,
    "J 21-24 month": 21,
    "K > 24 month": 24,
}
FEATURE_TO_SCALE_NEW = ["PACK_PRICE"]
TEMP_DROP_COLS = [
    "TOP_PACK",
    "TOP_PACK_CLEAN",
    "PACK_DURATION",
    "PACK_DURATION_CLEAN",
    "REGION",
    "PACK_TYPE",
]


def _extract_price(text: str):
    match = re.search(r"(\d+)\s*f", str(text))
    return int(match.group(1)) if match else None


def _extract_duration(text: str):
    match = re.search(r"(\d+)\s*(d|day|days|h|hour|hours|month)", str(text))
    return match.group(0) if match else None


def _extract_type(text: str):
    s = str(text)
    if "data" in s:
        return "data"
    if "on-net" in s or "onn" in s:
        return "onnet"
    if "all-net" in s or "allnet" in s:
        return "allnet"
    if "mixt" in s:
        return "mixt"
    if "wifi" in s:
        return "wifi"
    if "internat" in s:
        return "internat"
    return "other"


def _duration_to_hours(val):
    if val is None:
        return np.nan
    s = str(val).lower()
    if s in ("none", "nan"):
        return np.nan
    match = re.match(r"(\d+)([dh])", s)
    if match:
        num, unit = match.groups()
        num = int(num)
        if unit == "d":
            return num * 24
        if unit == "h":
            return num
    return np.nan


class FeatureEngineer:
    """
    Fits on X_train (exactly your notebook logic), then applies the same
    transforms to X_test / X_competition via .transform(), without returning artifacts.
    """

    def __init__(self, rare_threshold: int = 100):
        self.rare_threshold = rare_threshold
        self.value_counts_train = None
        self.tenure_median_train = None
        self.region_cols = None
        self.pack_type_cols = None
        self.scaler_new: Optional[ColumnTransformer] = None
        self.fitted = False

    def fit_transform(self, X_train: pd.DataFrame) -> pd.DataFrame:
        Xtr = X_train.copy()

        # TENURE: map + fill with train median
        Xtr["TENURE"] = Xtr["TENURE"].map(TENURE_MAPPING)
        self.tenure_median_train = Xtr["TENURE"].median()
        Xtr["TENURE"] = Xtr["TENURE"].fillna(self.tenure_median_train)

        # TOP_PACK rare handling based on TRAIN value_counts
        self.value_counts_train = Xtr["TOP_PACK"].value_counts()
        Xtr["TOP_PACK_CLEAN"] = Xtr["TOP_PACK"].apply(self._top_pack_clean_train)
        Xtr["TOP_PACK_CLEAN"] = (
            Xtr["TOP_PACK_CLEAN"]
            .astype(str)
            .str.lower()
            .str.replace(r"[\s_]+", " ", regex=True)
            .str.strip()
        )

        # Feature extraction
        Xtr["PACK_PRICE"] = Xtr["TOP_PACK_CLEAN"].apply(_extract_price)
        Xtr["PACK_DURATION"] = Xtr["TOP_PACK_CLEAN"].apply(_extract_duration)
        Xtr["PACK_TYPE"] = Xtr["TOP_PACK_CLEAN"].apply(_extract_type)
        Xtr["PACK_DURATION_CLEAN"] = (
            Xtr["PACK_DURATION"]
            .astype(str)
            .str.lower()
            .str.replace(r"\s+", "", regex=True)
        )
        Xtr["PACK_DURATION_HOURS"] = Xtr["PACK_DURATION_CLEAN"].apply(
            _duration_to_hours
        )

        # Fill new numeric with TRAIN median
        for col in ["PACK_PRICE", "PACK_DURATION_HOURS"]:
            Xtr[col] = Xtr[col].fillna(Xtr[col].median())

        # One-hot + remember train columns
        region_dummies_train = pd.get_dummies(Xtr["REGION"], prefix="REGION")
        pack_type_dummies_train = pd.get_dummies(Xtr["PACK_TYPE"], prefix="PACK_TYPE")
        Xtr = pd.concat([Xtr, region_dummies_train, pack_type_dummies_train], axis=1)
        self.region_cols = region_dummies_train.columns.tolist()
        self.pack_type_cols = pack_type_dummies_train.columns.tolist()

        # bool -> int
        for col in Xtr.select_dtypes("bool").columns:
            Xtr[col] = Xtr[col].astype(int)

        # Drop temp cols
        Xtr = Xtr.drop(columns=[c for c in TEMP_DROP_COLS if c in Xtr.columns])

        # Scale PACK_PRICE with ColumnTransformer (fit on TRAIN)
        self.scaler_new = ColumnTransformer(
            transformers=[("num", StandardScaler(), FEATURE_TO_SCALE_NEW)],
            remainder="passthrough",
        )
        Xtr_scaled = self.scaler_new.fit_transform(Xtr)
        other_cols_train = [c for c in Xtr.columns if c not in FEATURE_TO_SCALE_NEW]
        Xtr = pd.DataFrame(
            Xtr_scaled, columns=FEATURE_TO_SCALE_NEW + other_cols_train, index=Xtr.index
        )

        self.fitted = True
        return Xtr

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        Xte = X.copy()

        # TENURE: map + fill with TRAIN median
        Xte["TENURE"] = Xte["TENURE"].map(TENURE_MAPPING)
        Xte["TENURE"] = Xte["TENURE"].fillna(self.tenure_median_train)

        # TOP_PACK rare handling using TRAIN counts
        Xte["TOP_PACK_CLEAN"] = Xte["TOP_PACK"].apply(self._top_pack_clean_test)
        Xte["TOP_PACK_CLEAN"] = (
            Xte["TOP_PACK_CLEAN"]
            .astype(str)
            .str.lower()
            .str.replace(r"[\s_]+", " ", regex=True)
            .str.strip()
        )

        # Feature extraction
        Xte["PACK_PRICE"] = Xte["TOP_PACK_CLEAN"].apply(_extract_price)
        Xte["PACK_DURATION"] = Xte["TOP_PACK_CLEAN"].apply(_extract_duration)
        Xte["PACK_TYPE"] = Xte["TOP_PACK_CLEAN"].apply(_extract_type)
        Xte["PACK_DURATION_CLEAN"] = (
            Xte["PACK_DURATION"]
            .astype(str)
            .str.lower()
            .str.replace(r"\s+", "", regex=True)
        )
        Xte["PACK_DURATION_HOURS"] = Xte["PACK_DURATION_CLEAN"].apply(
            _duration_to_hours
        )

        # Fill new numeric with THIS dataset's medians
        for col in ["PACK_PRICE", "PACK_DURATION_HOURS"]:
            Xte[col] = Xte[col].fillna(Xte[col].median())

        # One-hot, then align to train columns
        region_dummies = pd.get_dummies(Xte["REGION"], prefix="REGION")
        pack_type_dummies = pd.get_dummies(Xte["PACK_TYPE"], prefix="PACK_TYPE")
        region_dummies = region_dummies.reindex(columns=self.region_cols, fill_value=0)
        pack_type_dummies = pack_type_dummies.reindex(
            columns=self.pack_type_cols, fill_value=0
        )
        Xte = pd.concat([Xte, region_dummies, pack_type_dummies], axis=1)

        # bool -> int
        for col in Xte.select_dtypes("bool").columns:
            Xte[col] = Xte[col].astype(int)

        # Drop temp cols
        Xte = Xte.drop(columns=[c for c in TEMP_DROP_COLS if c in Xte.columns])

        # Scale PACK_PRICE with the TRAIN-fitted scaler; keep same column order
        Xte_scaled = self.scaler_new.transform(Xte)
        other_cols_test = [c for c in Xte.columns if c not in FEATURE_TO_SCALE_NEW]
        Xte = pd.DataFrame(
            Xte_scaled, columns=FEATURE_TO_SCALE_NEW + other_cols_test, index=Xte.index
        )
        return Xte

   
    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError(
                "FeatureEngineer is not fitted. Call .fit_transform(X_train) first."
            )

    def _top_pack_clean_train(self, x):
        return x if self.value_counts_train[x] > self.rare_threshold else "OTHER"

    def _top_pack_clean_test(self, x):
        return (
            x
            if (
                x in self.value_counts_train
                and self.value_counts_train[x] > self.rare_threshold
            )
            else "OTHER"
        )

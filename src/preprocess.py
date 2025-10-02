# src/preprocess.py
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# --- 1) Missing values (matches notebook exactly) ---
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['REGION'] = df['REGION'].fillna('UNKOWN')
    df['TOP_PACK'] = df['TOP_PACK'].fillna('UNKOWN')

    for column in df.select_dtypes(['float64', 'int64']).columns:
        df[column] = df[column].fillna(df[column].median())

    return df

# --- 2) Standardize selected numeric features (matches notebook exactly) ---
def scale_features(df: pd.DataFrame, feature_to_scale=None) -> pd.DataFrame:
    df = df.copy()

    if feature_to_scale is None:
        feature_to_scale = ['MONTANT', 'REVENUE', 'ARPU_SEGMENT', 'DATA_VOLUME', 'ON_NET', 'ORANGE']

    has_churn = 'CHURN' in df.columns

    # Fit the transformer on the features only (exactly like the notebook),
    # but gracefully handle when CHURN is not present (competition set)
    fit_df = df.drop(columns=['CHURN']) if has_churn else df

    scaler = ColumnTransformer(
        transformers=[("num", StandardScaler(), feature_to_scale)],
        remainder="passthrough"
    )

    df_scaled = scaler.fit_transform(fit_df)

    # With remainder="passthrough", the output is:
    # [scaled feature_to_scale ...] + [all other columns in fit_df order]
    passthrough_cols = [c for c in fit_df.columns if c not in feature_to_scale]
    df_temp = pd.DataFrame(df_scaled, columns=feature_to_scale + passthrough_cols, index=df.index)

    # Write the scaled features back into the original df
    df[feature_to_scale] = df_temp[feature_to_scale]

    # Cast CHURN to int only if present (training/full dataset case)
    if has_churn:
        df['CHURN'] = df['CHURN'].astype(int)

    return df


# --- 3) Drop columns (matches notebook exactly) ---
def drop_unnecessary_columns(df: pd.DataFrame, to_drop=None) -> pd.DataFrame:
    df = df.copy()
    if to_drop is None:
        to_drop = ['user_id', 'MRG']
    df = df.drop(columns=[c for c in to_drop if c in df.columns])
    return df

# --- Optional: one-call pipeline that preserves the exact order from the notebook ---
def apply_notebook_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df = clean_data(df)
    df = scale_features(df)
    df = drop_unnecessary_columns(df)
    return df
import pandas as pd
 
 
def preprocess_single(transaction, feature_columns):
 
    df = pd.DataFrame([transaction])
 
    df['balanceDiffOrig'] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balanceDiffDest"] = df["newbalanceDest"] - df["oldbalanceDest"]
 
    df = pd.get_dummies(df, columns=["type"], drop_first=True, dtype=int)
 
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
 
    return df[feature_columns]
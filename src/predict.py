import pandas as pd

def predict_and_save(model, X_test, user_ids, filename="submission.csv"):
    y_pred_probs = model.predict_proba(X_test)[:, 1]
    y_pred_labels = (y_pred_probs >= 0.5).astype(int)
    submission = pd.DataFrame({
        "user_id": user_ids,
        "CHURN": y_pred_labels
    })
    submission.to_csv(filename, index=False)
    print(f"Submission file saved as {filename}")

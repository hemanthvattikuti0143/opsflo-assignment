"""Predict equipment failure: Logistic Regression vs Random Forest (AI4I 2020)."""
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
TARGET = "Machine failure"
# IDs carry no signal; TWF..RNF describe the failure itself, so keeping them leaks the target.
DROP = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


def add_features(df):
    """Physics-based features built only from sensor readings."""
    df = df.copy()
    df["temp_diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    df["power_w"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * 3.14159265 / 60
    df["wear_torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]
    return df


def main():
    df = pd.read_csv("data/ai4i2020.csv")
    print("shape", df.shape, "| missing", int(df.isnull().sum().sum()),
          "| duplicates", int(df.duplicated().sum()),
          "| failure rate", round(df[TARGET].mean(), 4))

    X = add_features(df.drop(columns=DROP + [TARGET]))
    y = df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    numeric = [c for c in X.columns if c != "Type"]
    prep = ColumnTransformer([("num", StandardScaler(), numeric),
                              ("type", OneHotEncoder(handle_unknown="ignore"), ["Type"])])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3,
                                                class_weight="balanced", random_state=SEED),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, model) in zip(axes, models.items()):
        pipe = Pipeline([("prep", prep), ("model", model)])
        cv_f1 = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="f1").mean()
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        rows.append({
            "model": name,
            "accuracy": accuracy_score(y_te, pred),
            "precision": precision_score(y_te, pred),
            "recall": recall_score(y_te, pred),
            "f1": f1_score(y_te, pred),
            "roc_auc": roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1]),
            "train_f1": f1_score(y_tr, pipe.predict(X_tr)),
            "cv_f1": cv_f1,
        })
        ConfusionMatrixDisplay.from_predictions(y_te, pred, ax=ax, colorbar=False)
        ax.set_title(name)
        joblib.dump(pipe, f"outputs/{name.lower().replace(' ', '_')}.joblib")
        names = pipe.named_steps["prep"].get_feature_names_out()
        weights = getattr(model, "feature_importances_", None)
        if weights is None:
            weights = model.coef_[0]
        top = pd.Series(weights, index=names).sort_values(key=abs, ascending=False).head(5)
        print(f"\n{name} top features:\n{top.round(3).to_string()}")

    result = pd.DataFrame(rows).round(3)
    result.to_csv("outputs/model_comparison.csv", index=False)
    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=130)
    print("\n" + result.T.to_string(header=False))


if __name__ == "__main__":
    main()

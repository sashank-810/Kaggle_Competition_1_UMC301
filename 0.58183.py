import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import roc_auc_score
from sklearn.cluster import KMeans

# ---- Config ----
RANDOM_STATE = 42
TARGET = "song_popularity"
ID_COL = "id"

# ---- Load ----
train = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/train.csv")
test  = pd.read_csv("/kaggle/input/iisc-umc-301-kaggle-competition-1/test.csv")

base_features = [c for c in train.columns if c not in [TARGET, ID_COL]]

# ---- Custom transformers ----
class MusicalFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        eps = 1e-6

        # Basic transforms
        if "song_duration_ms" in X:
            X["duration_min"] = X["song_duration_ms"] / 60000.0
            X["log_duration_ms"] = np.log1p(np.clip(X["song_duration_ms"], a_min=0, a_max=None))
        if "tempo" in X:
            X["tempo_bps"] = X["tempo"] / 60.0
            X["log_tempo"] = np.log1p(np.clip(X["tempo"], a_min=0, a_max=None))
        if "loudness" in X:
            X["loudness_linear"] = 10.0 ** (X["loudness"] / 10.0)
            X["loudness_sq"] = X["loudness"] ** 2

        # Beat/density
        if {"tempo","song_duration_ms"}.issubset(X.columns):
            X["est_total_beats"] = X["tempo"] * (X["song_duration_ms"] / 60000.0)
        if {"tempo_bps","energy"}.issubset(X.columns):
            X["energy_per_beat"] = X["energy"] / (X["tempo_bps"] + eps)

        # Interactions
        for a, b, name in [
            ("danceability","energy","dance_x_energy"),
            ("audio_valence","danceability","valence_x_dance"),
            ("audio_valence","energy","valence_x_energy"),
            ("acousticness","energy","acoustic_x_energy"),
            ("acousticness","liveness","acoustic_x_live"),
            ("speechiness","instrumentalness","speech_x_instr"),
        ]:
            if a in X and b in X:
                X[name] = X[a] * X[b]

        # Ratios
        if "acousticness" in X and "energy" in X:
            X["acoustic_over_energy"] = X["acousticness"] / (X["energy"] + eps)
        if "speechiness" in X and "instrumentalness" in X:
            X["speech_over_instr"] = X["speechiness"] / (X["instrumentalness"] + eps)
        if "liveness" in X and "danceability" in X:
            X["live_over_dance"] = X["liveness"] / (X["danceability"] + eps)

        # Key (circular)
        if "key" in X:
            key_clean = X["key"].fillna(-1)
            theta = 2*np.pi*key_clean/12.0
            valid = (key_clean >= 0) & (key_clean <= 11)
            X["key_sin"] = np.where(valid, np.sin(theta), 0.0)
            X["key_cos"] = np.where(valid, np.cos(theta), 0.0)

        # Decile bins for tempo / loudness
        for col in ["tempo", "loudness"]:
            if col in X:
                ranks = X[col].rank(pct=True)
                X[f"{col}_qbin"] = (ranks * 10).fillna(0).astype(int).clip(0,9)

        # Cleanups
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        return X

class KMeansFeaturizerAppend(BaseEstimator, TransformerMixin):
    """
    Fits KMeans on numeric engineered features and appends:
      - kmeans_dist_* (distances to centroids)
      - kmeans_label_* (one-hot cluster label)
    """
    def __init__(self, n_clusters=8, random_state=42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans_ = None
        self.fit_cols_ = None

    def fit(self, X, y=None):
        X_num = X.select_dtypes(include=[np.number]).copy()
        self.fit_cols_ = X_num.columns.tolist()
        med = X_num.median()
        X_num = X_num.fillna(med)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=20, random_state=self.random_state)
        self.kmeans_.fit(X_num[self.fit_cols_])
        return self

    def transform(self, X):
        X_out = X.copy()
        X_num = X_out.select_dtypes(include=[np.number]).copy()
        med = X_num.median()
        X_num = X_num.fillna(med)
        dists = self.kmeans_.transform(X_num[self.fit_cols_])
        labels = self.kmeans_.predict(X_num[self.fit_cols_])
        dist_df = pd.DataFrame(dists, columns=[f"kmeans_dist_{i}" for i in range(self.n_clusters)], index=X_out.index)
        label_df = pd.get_dummies(labels, prefix="kmeans_label")
        label_df.index = X_out.index
        X_out = pd.concat([X_out, dist_df, label_df], axis=1)
        return X_out

# ---- Build columns (fit on combined to stabilize engineering) ----
engineer = MusicalFeatureEngineer()
combined = pd.concat([train[base_features], test[base_features]], axis=0).reset_index(drop=True)
combined_eng = engineer.fit_transform(combined)

kmeans_appender = KMeansFeaturizerAppend(n_clusters=8, random_state=RANDOM_STATE)
kmeans_appender.fit(combined_eng)

combined_all = kmeans_appender.transform(combined_eng)
cat_cols = [c for c in combined_all.columns
            if c in ["audio_mode","time_signature"] or c.endswith("_qbin") or c.startswith("kmeans_label_")]
num_cols = [c for c in combined_all.columns if c not in cat_cols]

# ---- Preprocessing ----
numeric_pipeline = Pipeline([("imputer", SimpleImputer(strategy="median"))])
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse=False))
])

preproc = ColumnTransformer(
    [("num", numeric_pipeline, num_cols),
     ("cat", categorical_pipeline, cat_cols)],
    remainder="drop"
)

# ---- Model ----
from xgboost import XGBClassifier
xgb = XGBClassifier(
    objective="binary:logistic",
    eval_metric="auc",
    tree_method="hist",
    random_state=RANDOM_STATE,
    n_estimators=600,
    learning_rate=0.05,
)

from sklearn.pipeline import Pipeline
pipe = Pipeline([
    ("engineer", engineer),
    ("kmeans", kmeans_appender),
    ("preproc", preproc),
    ("xgb", xgb),
])

# ---- CV & Hyperparameter search ----
param_distributions = {
    "xgb__max_depth": [3,4,5,6,7,8],
    "xgb__min_child_weight": [1,2,4,6,8,10],
    "xgb__subsample": np.linspace(0.6,1.0,5),
    "xgb__colsample_bytree": np.linspace(0.6,1.0,5),
    "xgb__gamma": [0,0.1,0.5,1.0],
    "xgb__reg_alpha": [0, 0.001, 0.01, 0.1, 0.5, 1.0],
    "xgb__reg_lambda": [0.1,0.5,1.0,2.0,5.0,10.0],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

search = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=param_distributions,
    n_iter=40,                  # adjust up/down for speed vs quality
    scoring="roc_auc",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    random_state=RANDOM_STATE,
)

X = train[base_features]
y = train[TARGET].astype(int).values

search.fit(X, y)
print("Best CV AUC:", search.best_score_)
print("Best params:", search.best_params_)

best_model = search.best_estimator_
# Optionally, refit on full data (RandomizedSearchCV already did refit=True by default)
best_model.fit(X, y)

# ---- Predict test and write submission ----
test_pred_proba = best_model.predict_proba(test[base_features])[:, 1]
submission = pd.DataFrame({
    ID_COL: test[ID_COL].astype(int),
    "song_popularity": np.clip((test_pred_proba * 9999).round().astype(int), 0, 9999)
})
out_path = Path("/kaggle/working/submission.csv")
submission.to_csv(out_path, index=False)
print("good to go")
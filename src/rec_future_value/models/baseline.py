from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from ..data.features import tabular_features


def build_baselines(train_features, ridge_alpha=10.):
    table = tabular_features(train_features)
    categories = ["age_category", "gender_category", "province_category"]
    numeric = [c for c in table if c not in categories]
    transform = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    return {"mean": DummyRegressor(strategy="mean"),
            "ridge": Pipeline([("transform", transform),
                               ("regressor", Ridge(alpha=ridge_alpha))])}

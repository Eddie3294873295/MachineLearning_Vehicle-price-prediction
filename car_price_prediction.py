import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

df = pd.read_csv("Project/Vehicle/car details v4.csv")
train_set, test_set = train_test_split(df,test_size = 0.2, random_state=42)

train_labels = train_set["Price"].copy()
train_set = train_set.drop(["Price"],axis=1)

test_labels = test_set["Price"].copy()
test_set = test_set.drop(["Price"],axis=1)

def age_converter(X):
    s = pd.Series(X.squeeze())
    age = 2026 - pd.to_numeric(s, errors="coerce")
    return age.to_numpy().reshape(-1, 1)

def extract_first_number(X):
    s = pd.Series(X.squeeze()).astype("string")
    vals = s.str.extract(r'([0-9]+(?:\.[0-9]+)?)', expand=False)
    vals = pd.to_numeric(vals, errors="coerce")
    return vals.to_numpy().reshape(-1, 1)

horsepower_transformer = FunctionTransformer(
    extract_first_number,
    feature_names_out=lambda self, input_features: ["horsepower"]
)

torque_transformer = FunctionTransformer(
    extract_first_number,
    feature_names_out=lambda self, input_features: ["torque"]
)

engine_transformer = FunctionTransformer(
    extract_first_number,
    feature_names_out=lambda self, input_features: ["engine_cc"]
)

age_transformer = FunctionTransformer(
    age_converter,
    feature_names_out=lambda self, input_features: ["age"]
)

log_transformer = FunctionTransformer(
    np.log1p,
    feature_names_out="one-to-one"
)

cat_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("encoding", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

log_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("take_log", log_transformer),
    ("standardize", StandardScaler())
])

num_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("standardize", StandardScaler())
])

age_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("convert", age_transformer),
    ("standardize", StandardScaler())
])

torque_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("convert", torque_transformer),
    ("impute_num", SimpleImputer(strategy="median")),
    ("standardize", StandardScaler())
])

horsepower_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("convert", horsepower_transformer),
    ("impute_num", SimpleImputer(strategy="median")),
    ("standardize", StandardScaler())
])

engine_pipeline = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("convert", engine_transformer),
    ("impute_num", SimpleImputer(strategy="median")),
    ("standardize", StandardScaler())
])

cat_attr = ["Make", "Model", "Fuel Type", "Transmission", "Location", "Color", "Owner", "Seller Type", "Drivetrain"]
log_attr = ["Kilometer"]
num_attr = ["Length", "Width", "Height", "Fuel Tank Capacity"]

preprocessing = ColumnTransformer([
    ("num", num_pipeline, num_attr),
    ("log", log_pipeline, log_attr),
    ("cat", cat_pipeline, cat_attr),
    ("age", age_pipeline, ["Year"]),
    ("torque", torque_pipeline, ["Max Torque"]),
    ("horsepower", horsepower_pipeline, ["Max Power"]),
    ("engine", engine_pipeline, ["Engine"]),
])

lin_reg = make_pipeline(preprocessing, LinearRegression())
lin_reg.fit(train_set, train_labels)

train_prediction = lin_reg.predict(train_set)
train_rmse = root_mean_squared_error(train_prediction, train_labels)
print("Lin_train_rmse = ", train_rmse)
test_prediction = lin_reg.predict(test_set)
rmse = root_mean_squared_error(test_prediction, test_labels)
print("Lin_test_rmse = ", rmse)

rf_pipe = make_pipeline(
    preprocessing,
    RandomForestRegressor(random_state=42, n_jobs=-1)
)

param_distributions = [
    {
        "randomforestregressor__n_estimators": randint(100, 800),
        "randomforestregressor__max_depth": [None, 10, 20, 30, 40, 50],
        "randomforestregressor__max_features": ["sqrt", "log2", None, 0.3, 0.5, 0.7],
        "randomforestregressor__min_samples_split": randint(2, 20),
        "randomforestregressor__min_samples_leaf": randint(1, 10),
        "randomforestregressor__bootstrap": [True],
        "randomforestregressor__max_samples": [None, 0.5, 0.7, 0.9],
    },
    {
        "randomforestregressor__n_estimators": randint(100, 800),
        "randomforestregressor__max_depth": [None, 10, 20, 30, 40, 50],
        "randomforestregressor__max_features": ["sqrt", "log2", None, 0.3, 0.5, 0.7],
        "randomforestregressor__min_samples_split": randint(2, 20),
        "randomforestregressor__min_samples_leaf": randint(1, 10),
        "randomforestregressor__bootstrap": [False],
    }
]

random_search = RandomizedSearchCV(
    estimator=rf_pipe,
    param_distributions=param_distributions,
    n_iter=50,
    cv=5,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

random_search.fit(train_set, train_labels)
print("RF Best CV RMSE:", -random_search.best_score_)

final_model = random_search.best_estimator_
rf_predictions = final_model.predict(test_set)
rf_rmse = root_mean_squared_error(rf_predictions, test_labels)
print("RF_test_rmse = ",rf_rmse)
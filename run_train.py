# run_train.py
from src.data.load import load_csv
from src.data.cleaning import basic_clean, remove_outliers_iqr
from src.features.engineering import add_date_features, add_ratio_features, select_model_features
from src.pipeline.preprocessing import build_preprocessing_pipeline
from src.models.train import fit_ridge_with_cv as fit_ridge_cv, evaluate_model as evaluate, save_model
from sklearn.model_selection import train_test_split

# 1️⃣ Load
df = load_csv("data/raw/King_County_House_prices_dataset.csv")

# 2️⃣ Clean
df = basic_clean(df, drop_cols=["id"])
df = remove_outliers_iqr(df, cols=["sqft_living", "price"])

# 3️⃣ Feature engineering
df = add_date_features(df)
df = add_ratio_features(df)

# 4️⃣ Split
X = select_model_features(df)
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 5️⃣ Build preprocessing pipeline
numeric_cols = X_train.select_dtypes(include="number").columns.tolist()
categorical_cols = X_train.select_dtypes(include="object").columns.tolist()
preproc = build_preprocessing_pipeline(numeric_cols, categorical_cols)

# 6️⃣ Train model (ridge with CV)
gs = fit_ridge_cv(preproc, X_train, y_train)
print("✅ Best params:", gs.best_params_, "Best CV score:", gs.best_score_)

# 7️⃣ Evaluate
metrics = evaluate(gs.best_estimator_, X_test, y_test)
print("📊 Test metrics:", metrics)

# 8️⃣ Save model
save_path = save_model(gs.best_estimator_, name="kc_ridge_v1.joblib")
print("💾 Model saved at:", save_path)

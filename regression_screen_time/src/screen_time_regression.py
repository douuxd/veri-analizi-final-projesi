from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 1. Klasör ve dosya yolları
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "teen_screen_time.csv"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 2. Veriyi yükle
df = pd.read_csv(DATA_PATH)
print(f"Veri boyutu: {df.shape[0]} satır, {df.shape[1]} sütun")
print(f"Eksik değer sayısı (temizleme öncesi): {df.isna().sum().sum()}")
if "primary_platform" in df.columns:
    df["primary_platform"] = df["primary_platform"].fillna("None")

# Hedef değişken: anxiety_score (0-21)
y = df["anxiety_score"].astype(float)
print("\nHedef Değişken Özeti (anxiety_score):")
print(y.describe().round(2))

# 3. Kimlik ve veri sızıntısı yapan sütunları çıkar
drop_cols = ["teen_id", "anxiety_score", "high_anxiety"]
X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
print(f"\nModelde kullanılan özellik sayısı: {X.shape[1]}")
print("Sayısal:", num_cols)
print("Kategorik:", cat_cols)

# 4. EDA Grafikleri
# 4a. Hedef değişken dağılımı
plt.figure(figsize=(7, 4))
sns.histplot(y, bins=21, kde=True)
plt.title("Kaygı Skoru Dağılımı (anxiety_score)")
plt.xlabel("Kaygı Skoru (0-21)")
plt.ylabel("Frekans")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_target_distribution.png", dpi=150)
plt.close()

# 4b. Korelasyon ısı haritası (hedef dahil)
plt.figure(figsize=(11, 8))
corr_df = df[num_cols + ["anxiety_score"]].corr()
sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8})
plt.title("Ekran Süresi ve Yaşam Tarzı Korelasyon Matrisi")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_correlation_heatmap.png", dpi=150)
plt.close()

# 5. Eğitim / Test bölme
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Ön işleme hattı
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, num_cols),
    ("cat", categorical_pipe, cat_cols),
])

# 6. Regresyon modellerini karşılaştır
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
}

results = []
best_model_name = None
best_r2 = -np.inf
best_preds = None
best_pipe = None

print("\n=== MODEL KARŞILAŞTIRMASI ===")
for name, reg in models.items():
    pipe = Pipeline([("pre", preprocessor), ("model", reg)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    r2 = r2_score(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)

    results.append({
        "Model": name,
        "R2": r2,
        "RMSE": rmse,
        "MAE": mae,
    })

    if r2 > best_r2:
        best_r2 = r2
        best_model_name = name
        best_preds = preds
        best_pipe = pipe

results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nEn iyi model (R²'ye göre): {best_model_name}")

# 7. Sonuç Grafikleri
# 7a. Model karşılaştırma grafiği (R²)
plt.figure(figsize=(7, 4))
ax = sns.barplot(data=results_df, x="Model", y="R2")
plt.title("Regresyon Modelleri R² Karşılaştırması")
plt.ylabel("R² Skoru")
plt.xticks(rotation=15)
for p in ax.patches:
    ax.annotate(f"{p.get_height():.3f}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig(FIG_DIR / "result_model_comparison.png", dpi=150)
plt.close()

# 7b. Gerçek vs. Tahmin grafiği (en iyi model)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, best_preds, alpha=0.25, s=15)
min_val = min(y_test.min(), best_preds.min())
max_val = max(y_test.max(), best_preds.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="İdeal Tahmin (y = x)")
plt.title(f"Gerçek vs. Tahmin ({best_model_name})")
plt.xlabel("Gerçek Kaygı Skoru")
plt.ylabel("Tahmin Edilen Kaygı Skoru")
plt.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "result_actual_vs_predicted.png", dpi=150)
plt.close()

# 7c. Özellik Önemi (ağaç tabanlı en iyi model)
if hasattr(best_pipe.named_steps["model"], "feature_importances_"):
    imp_pipe = best_pipe
    imp_title = f"En Önemli 12 Özellik ({best_model_name})"
else:
    imp_pipe = Pipeline([("pre", preprocessor), ("model", models["Gradient Boosting"])])
    imp_pipe.fit(X_train, y_train)
    imp_title = "En Önemli 12 Özellik (Gradient Boosting)"

feature_names = imp_pipe.named_steps["pre"].get_feature_names_out()
importances = imp_pipe.named_steps["model"].feature_importances_
imp_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .head(12)
)
imp_df["Feature"] = imp_df["Feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=imp_df, x="Importance", y="Feature")
plt.title(imp_title)
plt.xlabel("Önem Skoru")
plt.ylabel("Özellik")
plt.tight_layout()
plt.savefig(FIG_DIR / "result_feature_importance.png", dpi=150)
plt.close()

print(f"\nGrafikler kaydedildi: {FIG_DIR}")

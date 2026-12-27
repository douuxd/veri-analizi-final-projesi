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
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

# 1. Klasör ve dosya yolları
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "near_earth_asteroids_2025.csv"
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

sns.set_theme(style="whitegrid")

# 2. Veriyi yükle
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"Veri boyutu: {df.shape[0]} satır, {df.shape[1]} sütun")

# Hedef değişken: Potansiyel Tehlikeli Asteroit (pha) -> 0/1
y = df["pha"].astype(int)
print("\nSınıf Dağılımı (pha):")
print(y.value_counts())
print((y.value_counts(normalize=True) * 100).round(2).astype(str) + "%")

# 3. Gereksiz ve veri sızıntısı (leakage) yapan sütunları çıkar
drop_cols = [
    # Hedef
    "pha",
    # Kimlik / metin / tarih
    "spkid", "full_name", "pdes", "name", "first_obs", "last_obs",
    # Çok yüksek boş veri oranı (%94+)
    "albedo", "rot_per",
    # Veri sızıntısı (NASA pha tanımı moid ve H/çap eşiklerine dayanır)
    "moid_au", "moid_km", "moid_lunar_distances",
    "H", "diameter_km", "diameter_m", "diameter_is_estimated", "size_category",
]
X = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

print(f"\nModelde kullanılan özellik sayısı: {X.shape[1]}")
print("Özellikler:", list(X.columns))

# 4. EDA Grafikleri
# 4a. Sınıf dağılımı
plt.figure(figsize=(6, 4))
ax = sns.countplot(x=y.map({0: "Tehlikesiz (False)", 1: "Tehlikeli (True)"}))
plt.title("Asteroit Tehlike Sınıfı Dağılımı (pha)")
plt.xlabel("Sınıf")
plt.ylabel("Adet")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=10)
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_class_distribution.png", dpi=150)
plt.close()

# 4b. Korelasyon ısı haritası
num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

plt.figure(figsize=(10, 8))
corr = X[num_cols].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8})
plt.title("Yörünge Özellikleri Korelasyon Matrisi")
plt.tight_layout()
plt.savefig(FIG_DIR / "eda_correlation_heatmap.png", dpi=150)
plt.close()

# 5. Eğitim / Test bölme (stratify ile sınıf oranını koru)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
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

# 6. Modelleri tanımla ve karşılaştır (dengesiz sınıf için class_weight="balanced")
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=15, class_weight="balanced", random_state=42, n_jobs=-1
    ),
}

results = []
roc_data = {}
best_model_name = None
best_f1 = -1
best_pipeline = None
best_preds = None

print("\n=== MODEL KARŞILAŞTIRMASI ===")
for name, clf in models.items():
    pipe = Pipeline([("pre", preprocessor), ("model", clf)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    probs = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    f1 = f1_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs)

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-Score": f1,
        "ROC-AUC": auc,
    })
    roc_data[name] = (probs, auc)

    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name
        best_pipeline = pipe
        best_preds = preds

results_df = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
print(results_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print(f"\nEn iyi model (F1-Score'a göre): {best_model_name}")

# 7. Sonuç Grafikleri
# 7a. Confusion Matrix (en iyi model)
cm = confusion_matrix(y_test, best_preds)
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm, annot=True, fmt="d", cmap="Blues",
    xticklabels=["Tehlikesiz (0)", "Tehlikeli (1)"],
    yticklabels=["Tehlikesiz (0)", "Tehlikeli (1)"],
)
plt.title(f"Confusion Matrix - {best_model_name}")
plt.xlabel("Tahmin Edilen")
plt.ylabel("Gerçek")
plt.tight_layout()
plt.savefig(FIG_DIR / "result_confusion_matrix.png", dpi=150)
plt.close()

# 7b. ROC Eğrisi (tüm modeller)
plt.figure(figsize=(7, 5))
for name, (probs, auc) in roc_data.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], "k--", label="Rastgele (AUC = 0.50)")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Eğrisi Karşılaştırması")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(FIG_DIR / "result_roc_curve.png", dpi=150)
plt.close()

# 7c. Özellik Önemi (Random Forest)
rf_pipe = Pipeline([("pre", preprocessor), ("model", models["Random Forest"])])
rf_pipe.fit(X_train, y_train)
feature_names = rf_pipe.named_steps["pre"].get_feature_names_out()
importances = rf_pipe.named_steps["model"].feature_importances_
imp_df = (
    pd.DataFrame({"Feature": feature_names, "Importance": importances})
    .sort_values("Importance", ascending=False)
    .head(12)
)
imp_df["Feature"] = imp_df["Feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=imp_df, x="Importance", y="Feature")
plt.title("En Önemli 12 Özellik (Random Forest)")
plt.xlabel("Önem Skoru")
plt.ylabel("Özellik")
plt.tight_layout()
plt.savefig(FIG_DIR / "result_feature_importance.png", dpi=150)
plt.close()

print(f"\nGrafikler kaydedildi: {FIG_DIR}")

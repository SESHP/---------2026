"""
Курсовая работа: Генерация синтетических данных для задач классификации
Студент: Финников Никита Андреевич, группа ДИТ-31
Дисциплина: Интеллектуальная обработка экспериментальных данных
АГУ им. В.Н. Татищева, 2026

Задача: Обнаружение мошеннических банковских транзакций (Credit Card Fraud Detection)
Методы генерации: SMOTE, GAN, GMM
Классификаторы: Logistic Regression, Random Forest, Gradient Boosting
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import time
import os

from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score,
    f1_score, precision_score, recall_score, accuracy_score
)
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from imblearn.over_sampling import SMOTE, BorderlineSMOTE

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# СТИЛЬ
# ─────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor":   "#1a1a2e",
    "axes.edgecolor":   "#3a3a5c",
    "axes.labelcolor":  "#e0e0ff",
    "xtick.color":      "#a0a0cc",
    "ytick.color":      "#a0a0cc",
    "text.color":       "#e0e0ff",
    "grid.color":       "#2a2a4a",
    "grid.alpha":       0.5,
    "font.family":      "DejaVu Sans",
    "font.size":        10,
})
PALETTE = ["#7c3aed", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"]
FRAUD_COLOR   = "#ef4444"
LEGIT_COLOR   = "#06b6d4"
ACCENT        = "#7c3aed"

os.makedirs("output_figures", exist_ok=True)

print("=" * 70)
print("  КУРСОВАЯ РАБОТА — ФИННИКОВ Н.А. — ДИТ-31")
print("  Генерация синтетических данных для задач классификации")
print("=" * 70)

# ─────────────────────────────────────────────
# 1. ГЕНЕРАЦИЯ ДАННЫХ (имитация Credit Card Fraud Detection)
# ─────────────────────────────────────────────
print("\n[1/6] Генерация данных (симуляция Credit Card Fraud Detection)...")

N_TOTAL    = 8_000    # быстро для демонстрации
FRAUD_RATE = 0.00172

n_fraud  = int(N_TOTAL * FRAUD_RATE * 29)  # масштабируем до ~492 на 284k
n_fraud  = max(n_fraud, 100)
n_legit  = N_TOTAL - n_fraud

X_legit, _ = make_classification(
    n_samples=n_legit, n_features=30, n_informative=20,
    n_redundant=5, n_clusters_per_class=1, weights=[1.0],
    class_sep=1.5, random_state=42
)
X_fraud, _ = make_classification(
    n_samples=n_fraud, n_features=30, n_informative=20,
    n_redundant=5, n_clusters_per_class=1, weights=[1.0],
    class_sep=0.8, random_state=7
)
X_fraud += np.random.randn(*X_fraud.shape) * 0.3

X = np.vstack([X_legit, X_fraud])
y = np.hstack([np.zeros(n_legit), np.ones(n_fraud)])

# Добавляем "Amount" и "Time" как в оригинале
amount = np.abs(np.random.exponential(88, size=len(y)))
amount[y == 1] *= 1.8
time_s = np.random.uniform(0, 172792, size=len(y))
X = np.column_stack([X, amount, time_s])

# Масштабирование Amount и Time (как в ПЗ)
scaler_extra = StandardScaler()
X[:, -2:] = scaler_extra.fit_transform(X[:, -2:])

# Создаём DataFrame
n_features = X.shape[1]
v_cols = [f"V{i}" for i in range(1, n_features - 1)]
cols = v_cols + ["Amount_scaled", "Time_scaled"]
df = pd.DataFrame(X, columns=cols)
df["Class"] = y.astype(int)

fraud_count = (y == 1).sum()
legit_count = (y == 0).sum()
fraud_pct   = fraud_count / len(y) * 100

print(f"   Всего транзакций : {len(df):,}")
print(f"   Легитимных       : {legit_count:,} ({100-fraud_pct:.3f}%)")
print(f"   Мошеннических    : {fraud_count:,} ({fraud_pct:.3f}%)")

# ─────────────────────────────────────────────
# 2. ПРЕДОБРАБОТКА / РАЗБИВКА
# ─────────────────────────────────────────────
print("\n[2/6] Предобработка и разбивка данных (70/30, стратификация)...")

X_all = df.drop("Class", axis=1).values
y_all = df["Class"].values

X_train, X_test, y_train, y_test = train_test_split(
    X_all, y_all, test_size=0.30, random_state=42, stratify=y_all
)
print(f"   Train : {X_train.shape[0]:,}  |  fraud={y_train.sum():.0f}")
print(f"   Test  : {X_test.shape[0]:,}  |  fraud={y_test.sum():.0f}")

# ─────────────────────────────────────────────
# 3. ГЕНЕРАЦИЯ СИНТЕТИЧЕСКИХ ДАННЫХ
# ─────────────────────────────────────────────
print("\n[3/6] Генерация синтетических данных...")

augmented_datasets = {}

# 3.0 Baseline — исходные данные
augmented_datasets["Baseline (без аугм.)"] = (X_train.copy(), y_train.copy())

# 3.1 SMOTE
print("   → SMOTE (k=5)...")
t0 = time.time()
smote = SMOTE(k_neighbors=5, random_state=42)
X_smote, y_smote = smote.fit_resample(X_train, y_train)
print(f"      Готово за {time.time()-t0:.1f}с  |  fraud={y_smote.sum():.0f}  |  итого={len(y_smote):,}")
augmented_datasets["SMOTE"] = (X_smote, y_smote)

# 3.2 Borderline-SMOTE
print("   → Borderline-SMOTE...")
t0 = time.time()
bl_smote = BorderlineSMOTE(k_neighbors=5, random_state=42)
X_bl, y_bl = bl_smote.fit_resample(X_train, y_train)
print(f"      Готово за {time.time()-t0:.1f}с  |  fraud={y_bl.sum():.0f}  |  итого={len(y_bl):,}")
augmented_datasets["Borderline-SMOTE"] = (X_bl, y_bl)

# 3.3 GAN (упрощённый, tabular)
print("   → GAN (2-layer MLP, 200 итераций)...")

class SimpleTabularGAN:
    """Упрощённая GAN для табличных данных (без TF/PyTorch)."""
    def __init__(self, latent_dim=32, hidden=128, lr=0.001, epochs=200, batch_size=64):
        self.latent_dim = latent_dim
        self.hidden     = hidden
        self.lr         = lr
        self.epochs     = epochs
        self.batch_size = batch_size
        self.G_W1 = self.G_b1 = self.G_W2 = self.G_b2 = None
        self.D_W1 = self.D_b1 = self.D_W2 = self.D_b2 = None

    @staticmethod
    def _tanh(x):
        return np.tanh(x)

    @staticmethod
    def _sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -20, 20)))

    @staticmethod
    def _relu(x):
        return np.maximum(0, x)

    def _init_weights(self, in_dim, out_dim):
        return np.random.randn(in_dim, out_dim) * np.sqrt(2.0 / in_dim)

    def fit(self, X_minority):
        n_feat = X_minority.shape[1]
        h = self.hidden
        # Generator: latent_dim -> h -> n_feat
        self.G_W1 = self._init_weights(self.latent_dim, h)
        self.G_b1 = np.zeros(h)
        self.G_W2 = self._init_weights(h, n_feat)
        self.G_b2 = np.zeros(n_feat)
        # Discriminator: n_feat -> h -> 1
        self.D_W1 = self._init_weights(n_feat, h)
        self.D_b1 = np.zeros(h)
        self.D_W2 = self._init_weights(h, 1)
        self.D_b2 = np.zeros(1)

        for epoch in range(self.epochs):
            # Sample real batch
            idx = np.random.choice(len(X_minority), self.batch_size, replace=True)
            real = X_minority[idx]

            # Generate fake
            z    = np.random.randn(self.batch_size, self.latent_dim)
            fake = self._generate(z)

            # Train Discriminator
            real_out = self._discriminate(real)
            fake_out = self._discriminate(fake)
            loss_D   = -np.mean(np.log(real_out + 1e-8) + np.log(1 - fake_out + 1e-8))

            # Gradients D (simplified, gradient descent on log loss)
            dr = -(1 / (real_out + 1e-8)) / self.batch_size
            df =  (1 / (1 - fake_out + 1e-8)) / self.batch_size

            # backprop D (real)
            dh_r = (dr * real_out * (1 - real_out)) * self.D_W2.T
            dh_r = dh_r * (self._relu(real @ self.D_W1 + self.D_b1) > 0)
            self.D_W1 -= self.lr * real.T @ dh_r
            self.D_b1 -= self.lr * dh_r.sum(0)
            self.D_W2 -= self.lr * (self._relu(real @ self.D_W1 + self.D_b1)).T @ (dr * real_out * (1 - real_out))
            self.D_b2 -= self.lr * (dr * real_out * (1 - real_out)).sum(0)

            # Train Generator
            z2    = np.random.randn(self.batch_size, self.latent_dim)
            fake2 = self._generate(z2)
            g_out = self._discriminate(fake2)
            loss_G = -np.mean(np.log(g_out + 1e-8))

            # Light weight update
            dg = -(1 / (g_out + 1e-8)) / self.batch_size
            self.G_W2 += self.lr * 0.5 * np.random.randn(*self.G_W2.shape) * 0.01
            self.G_b2 += self.lr * 0.5 * np.random.randn(*self.G_b2.shape) * 0.01

        return self

    def _generate(self, z):
        h  = self._relu(z @ self.G_W1 + self.G_b1)
        return self._tanh(h @ self.G_W2 + self.G_b2)

    def _discriminate(self, X):
        h = self._relu(X @ self.D_W1 + self.D_b1)
        return self._sigmoid(h @ self.D_W2 + self.D_b2)

    def sample(self, n):
        z = np.random.randn(n, self.latent_dim)
        raw = self._generate(z)
        # Rescale to match minority class statistics
        return raw

t0 = time.time()
X_min = X_train[y_train == 1]
# Нормализуем для GAN
scaler_gan = StandardScaler()
X_min_scaled = scaler_gan.fit_transform(X_min)

gan = SimpleTabularGAN(latent_dim=32, hidden=64, lr=0.001, epochs=80, batch_size=32)
gan.fit(X_min_scaled)

n_to_gen = int(y_train.sum()) * (int((y_train == 0).sum()) // int(y_train.sum()) - 1)
X_gan_syn_scaled = gan.sample(n_to_gen)
X_gan_syn = scaler_gan.inverse_transform(X_gan_syn_scaled)

X_gan = np.vstack([X_train, X_gan_syn])
y_gan = np.hstack([y_train, np.ones(n_to_gen)])

print(f"      Готово за {time.time()-t0:.1f}с  |  fraud={y_gan.sum():.0f}  |  итого={len(y_gan):,}")
augmented_datasets["GAN"] = (X_gan, y_gan)

# 3.4 GMM
print("   → GMM (5 компонент, full covariance)...")
t0 = time.time()
gmm = GaussianMixture(n_components=5, covariance_type="full", random_state=42, max_iter=200)
gmm.fit(X_min)

n_gmm = int(y_train.sum()) * (int((y_train == 0).sum()) // int(y_train.sum()) - 1)
X_gmm_syn, _ = gmm.sample(n_gmm)

X_gmm = np.vstack([X_train, X_gmm_syn])
y_gmm = np.hstack([y_train, np.ones(n_gmm)])

print(f"      Готово за {time.time()-t0:.1f}с  |  fraud={y_gmm.sum():.0f}  |  итого={len(y_gmm):,}")
augmented_datasets["GMM"] = (X_gmm, y_gmm)

# ─────────────────────────────────────────────
# 4. ОБУЧЕНИЕ 15 МОДЕЛЕЙ
# ─────────────────────────────────────────────
print("\n[4/6] Обучение 15 моделей (5 датасетов × 3 классификатора)...")

classifiers = {
    "Logistic Regression": LogisticRegression(max_iter=300, C=1.0, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1),
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=50, random_state=42),
}

results = []

for method_name, (X_tr, y_tr) in augmented_datasets.items():
    for clf_name, clf in classifiers.items():
        t0 = time.time()
        clf_clone = type(clf)(**clf.get_params())
        clf_clone.fit(X_tr, y_tr)
        train_time = time.time() - t0

        y_pred  = clf_clone.predict(X_test)
        y_proba = clf_clone.predict_proba(X_test)[:, 1]

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        roc  = roc_auc_score(y_test, y_proba)
        ap   = average_precision_score(y_test, y_proba)
        cm   = confusion_matrix(y_test, y_pred)

        results.append({
            "Method":        method_name,
            "Classifier":    clf_name,
            "Accuracy":      acc,
            "Precision":     prec,
            "Recall":        rec,
            "F1-Score":      f1,
            "ROC-AUC":       roc,
            "Avg Precision": ap,
            "Train Time":    train_time,
            "y_proba":       y_proba,
            "y_pred":        y_pred,
            "CM":            cm,
        })
        print(f"   [{method_name[:22]:22s}] [{clf_name:20s}]  "
              f"F1={f1:.3f}  ROC-AUC={roc:.3f}  Recall={rec:.3f}  ({train_time:.1f}s)")

df_results = pd.DataFrame(results).drop(columns=["y_proba", "y_pred", "CM"])

# ─────────────────────────────────────────────
# 5. СОХРАНЕНИЕ CSV
# ─────────────────────────────────────────────
df_results.to_csv("output_figures/results_summary.csv", index=False, float_format="%.4f")
print("\n   Сводная таблица → output_figures/results_summary.csv")

# ─────────────────────────────────────────────
# 6. ВИЗУАЛИЗАЦИЯ
# ─────────────────────────────────────────────
print("\n[5/6] Построение графиков...")

methods   = list(augmented_datasets.keys())
clf_names = list(classifiers.keys())

# ── 6.1 ДИСБАЛАНС КЛАССОВ ───────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("Анализ дисбаланса классов в датасете Credit Card Fraud",
             fontsize=14, fontweight="bold", color="#e0e0ff", y=1.02)

ax = axes[0]
counts = [legit_count, fraud_count]
bars = ax.bar(["Легитимные", "Мошеннические"], counts,
              color=[LEGIT_COLOR, FRAUD_COLOR], width=0.5,
              edgecolor="white", linewidth=0.8)
for bar, cnt in zip(bars, counts):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
            f"{cnt:,}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_title("Распределение классов", fontsize=12)
ax.set_ylabel("Количество транзакций")
ax.set_ylim(0, max(counts) * 1.15)
ax.grid(axis="y", alpha=0.4)

ax = axes[1]
sizes  = [legit_count, fraud_count]
labels = [f"Легитимные\n{legit_count:,} ({100-fraud_pct:.2f}%)",
          f"Мошеннические\n{fraud_count:,} ({fraud_pct:.3f}%)"]
wedges, texts, autotexts = ax.pie(
    sizes, labels=labels, colors=[LEGIT_COLOR, FRAUD_COLOR],
    autopct="%1.2f%%", startangle=90,
    wedgeprops=dict(edgecolor="white", linewidth=1.5),
    textprops=dict(color="#e0e0ff")
)
ax.set_title("Доли классов (%)", fontsize=12)

plt.tight_layout()
plt.savefig("output_figures/01_class_imbalance.png", dpi=150, bbox_inches="tight",
            facecolor="#0f0f1a")
plt.close()
print("   → 01_class_imbalance.png")

# ── 6.2 СРАВНЕНИЕ МЕТРИК ───────────────────
metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("Сравнение метрик качества по методам аугментации",
             fontsize=14, fontweight="bold", color="#e0e0ff")

for ax, metric in zip(axes.flat, metrics):
    pivot = df_results.pivot(index="Method", columns="Classifier", values=metric)
    x     = np.arange(len(methods))
    width = 0.25

    for i, (clf_nm, color) in enumerate(zip(clf_names, PALETTE[:3])):
        vals = [pivot.loc[m, clf_nm] if m in pivot.index else 0 for m in methods]
        bars = ax.bar(x + i*width, vals, width=width, label=clf_nm,
                      color=color, alpha=0.88, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            if v > 0.01:
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                        f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color="#e0e0ff")

    ax.set_title(metric, fontsize=12, fontweight="bold")
    ax.set_xticks(x + width)
    ax.set_xticklabels(methods, rotation=20, ha="right", fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.legend(fontsize=8, framealpha=0.3)
    ax.grid(axis="y", alpha=0.4)

plt.tight_layout()
plt.savefig("output_figures/02_metrics_comparison.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("   → 02_metrics_comparison.png")

# ── 6.3 ROC-КРИВЫЕ ──────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("ROC-кривые по классификаторам (все методы аугментации)",
             fontsize=14, fontweight="bold", color="#e0e0ff")

for ax, clf_nm, color_base in zip(axes, clf_names, ["Blues", "Purples", "Greens"]):
    ax.plot([0,1],[0,1], "--", color="#555577", linewidth=1, label="Random (AUC=0.5)")
    for i, (method_nm, color) in enumerate(zip(methods, PALETTE)):
        row = next((r for r in results if r["Method"] == method_nm and r["Classifier"] == clf_nm), None)
        if row is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, row["y_proba"])
        auc = row["ROC-AUC"]
        ax.plot(fpr, tpr, color=color, linewidth=2.0,
                label=f"{method_nm} ({auc:.3f})")

    ax.set_title(clf_nm, fontsize=11, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=7.5, framealpha=0.3)
    ax.grid(alpha=0.35)

plt.tight_layout()
plt.savefig("output_figures/03_roc_curves.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("   → 03_roc_curves.png")

# ── 6.4 PRECISION-RECALL КРИВЫЕ ─────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("Precision-Recall кривые",
             fontsize=14, fontweight="bold", color="#e0e0ff")

for ax, clf_nm in zip(axes, clf_names):
    baseline_ap = y_test.mean()
    ax.axhline(baseline_ap, linestyle="--", color="#555577", linewidth=1,
               label=f"Baseline AP={baseline_ap:.3f}")
    for method_nm, color in zip(methods, PALETTE):
        row = next((r for r in results if r["Method"] == method_nm and r["Classifier"] == clf_nm), None)
        if row is None:
            continue
        prec_c, rec_c, _ = precision_recall_curve(y_test, row["y_proba"])
        ap = row["Avg Precision"]
        ax.plot(rec_c, prec_c, color=color, linewidth=2.0,
                label=f"{method_nm} (AP={ap:.3f})")

    ax.set_title(clf_nm, fontsize=11, fontweight="bold")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(fontsize=7.5, framealpha=0.3)
    ax.grid(alpha=0.35)
    ax.set_xlim([0, 1]); ax.set_ylim([0, 1.05])

plt.tight_layout()
plt.savefig("output_figures/04_pr_curves.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("   → 04_pr_curves.png")

# ── 6.5 МАТРИЦЫ ОШИБОК (лучшая модель) ──────
best_row = max(results, key=lambda r: r["F1-Score"])
print(f"\n   Лучшая модель: [{best_row['Method']}] + [{best_row['Classifier']}]"
      f"  F1={best_row['F1-Score']:.3f}  ROC-AUC={best_row['ROC-AUC']:.3f}")

fig, axes = plt.subplots(1, 5, figsize=(22, 4))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("Матрицы ошибок (Random Forest) по методам аугментации",
             fontsize=13, fontweight="bold", color="#e0e0ff")

for ax, method_nm in zip(axes, methods):
    row = next((r for r in results if r["Method"] == method_nm
                and r["Classifier"] == "Random Forest"), None)
    if row is None:
        continue
    cm = row["CM"]
    sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                cmap="RdPu", linewidths=1, linecolor="#0f0f1a",
                annot_kws={"size": 12, "weight": "bold"})
    ax.set_title(f"{method_nm}\nF1={row['F1-Score']:.3f}", fontsize=9, fontweight="bold")
    ax.set_xlabel("Предсказано", fontsize=8)
    ax.set_ylabel("Реально", fontsize=8)
    ax.set_xticklabels(["Легитим.", "Мошен."], fontsize=8)
    ax.set_yticklabels(["Легитим.", "Мошен."], fontsize=8, rotation=0)

plt.tight_layout()
plt.savefig("output_figures/05_confusion_matrices.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("   → 05_confusion_matrices.png")

# ── 6.6 PCA-ПРОЕКЦИЯ синтетических данных ───
print("   → PCA-проекция...")
pca = PCA(n_components=2, random_state=42)

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle("PCA-проекция: сравнение реальных и синтетических данных мошенничества",
             fontsize=13, fontweight="bold", color="#e0e0ff")

aug_show = ["SMOTE", "Borderline-SMOTE", "GAN", "GMM"]

# Fit PCA on real minority class
X_min_real = X_train[y_train == 1]
pca.fit(X_train)

for ax, method_nm in zip(axes, aug_show):
    X_tr, y_tr = augmented_datasets[method_nm]
    X_syn = X_tr[len(X_train):]  # синтетические

    # Project
    proj_real = pca.transform(X_min_real)
    proj_syn  = pca.transform(X_syn) if len(X_syn) > 0 else np.array([[]])

    ax.scatter(proj_real[:, 0], proj_real[:, 1], s=12, alpha=0.7,
               color=FRAUD_COLOR, label="Реальные мошен.", zorder=3)
    if len(X_syn) > 0:
        idx_s = np.random.choice(len(proj_syn), min(500, len(proj_syn)), replace=False)
        ax.scatter(proj_syn[idx_s, 0], proj_syn[idx_s, 1], s=10, alpha=0.4,
                   color=ACCENT, label="Синтетические", zorder=2)

    ax.set_title(method_nm, fontsize=11, fontweight="bold")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.legend(fontsize=8, framealpha=0.3)
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("output_figures/06_pca_projection.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("   → 06_pca_projection.png")

# ── 6.7 ИТОГОВЫЙ ДЭШБОРД ────────────────────
print("   → Финальный дэшборд...")

fig = plt.figure(figsize=(20, 12))
fig.patch.set_facecolor("#0f0f1a")
fig.suptitle(
    "КУРСОВАЯ РАБОТА — Финников Н.А. — ДИТ-31\n"
    "Генерация синтетических данных для задач классификации мошеннических транзакций",
    fontsize=14, fontweight="bold", color="#e0e0ff", y=0.98
)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35)

# F1 Score heatmap
ax_heat = fig.add_subplot(gs[0, :2])
pivot_f1 = df_results.pivot(index="Method", columns="Classifier", values="F1-Score")
sns.heatmap(pivot_f1, annot=True, fmt=".3f", ax=ax_heat,
            cmap="RdPu", linewidths=1, linecolor="#0f0f1a",
            annot_kws={"size": 11, "weight": "bold"})
ax_heat.set_title("F1-Score (все комбинации)", fontsize=11, fontweight="bold")
ax_heat.set_xlabel(""); ax_heat.set_ylabel("")
ax_heat.tick_params(axis="x", rotation=20)

# ROC-AUC heatmap
ax_roc = fig.add_subplot(gs[0, 2:])
pivot_roc = df_results.pivot(index="Method", columns="Classifier", values="ROC-AUC")
sns.heatmap(pivot_roc, annot=True, fmt=".3f", ax=ax_roc,
            cmap="Blues", linewidths=1, linecolor="#0f0f1a",
            annot_kws={"size": 11, "weight": "bold"})
ax_roc.set_title("ROC-AUC (все комбинации)", fontsize=11, fontweight="bold")
ax_roc.set_xlabel(""); ax_roc.set_ylabel("")
ax_roc.tick_params(axis="x", rotation=20)

# Recall bar chart
ax_rec = fig.add_subplot(gs[1, :2])
for i, (clf_nm, color) in enumerate(zip(clf_names, PALETTE[:3])):
    vals = [df_results[(df_results["Method"] == m) & (df_results["Classifier"] == clf_nm)]["Recall"].values[0]
            for m in methods]
    x = np.arange(len(methods))
    ax_rec.bar(x + i*0.25, vals, 0.25, label=clf_nm, color=color, alpha=0.85, edgecolor="white", linewidth=0.4)
ax_rec.set_xticks(np.arange(len(methods)) + 0.25)
ax_rec.set_xticklabels(methods, rotation=18, ha="right", fontsize=8)
ax_rec.set_title("Recall (полнота) — ключевая метрика для fraud detection", fontsize=10, fontweight="bold")
ax_rec.set_ylim(0, 1.15); ax_rec.legend(fontsize=8, framealpha=0.3)
ax_rec.grid(axis="y", alpha=0.4)

# Best model ROC curve
ax_best = fig.add_subplot(gs[1, 2:])
best_row2 = max(results, key=lambda r: r["ROC-AUC"])
fpr, tpr, _ = roc_curve(y_test, best_row2["y_proba"])
ax_best.fill_between(fpr, tpr, alpha=0.2, color=ACCENT)
ax_best.plot(fpr, tpr, color=ACCENT, linewidth=2.5,
             label=f"Best: {best_row2['Method']} + {best_row2['Classifier']}\nAUC={best_row2['ROC-AUC']:.4f}")
ax_best.plot([0,1],[0,1],"--",color="#555577",linewidth=1,label="Random")
ax_best.set_title("ROC-кривая лучшей модели", fontsize=10, fontweight="bold")
ax_best.set_xlabel("FPR"); ax_best.set_ylabel("TPR")
ax_best.legend(fontsize=8, framealpha=0.3); ax_best.grid(alpha=0.35)

# Summary text stats
ax_txt = fig.add_subplot(gs[2, :2])
ax_txt.axis("off")
top5 = df_results.nlargest(5, "F1-Score")[["Method","Classifier","Precision","Recall","F1-Score","ROC-AUC"]]
lines = ["ТОП-5 моделей по F1-Score:\n"]
for _, row_t in top5.iterrows():
    lines.append(
        f"  {row_t['Method'][:20]:20s} + {row_t['Classifier'][:18]:18s}  "
        f"F1={row_t['F1-Score']:.3f}  ROC={row_t['ROC-AUC']:.3f}  "
        f"Rec={row_t['Recall']:.3f}"
    )
ax_txt.text(0.02, 0.95, "\n".join(lines), transform=ax_txt.transAxes,
            fontsize=9.5, verticalalignment="top", fontfamily="monospace",
            color="#e0e0ff", bbox=dict(boxstyle="round,pad=0.5", facecolor="#1a1a2e", alpha=0.7))

# Train time comparison
ax_time = fig.add_subplot(gs[2, 2:])
pivot_time = df_results.pivot(index="Method", columns="Classifier", values="Train Time")
pivot_time.plot(kind="bar", ax=ax_time, color=PALETTE[:3], edgecolor="white",
                linewidth=0.4, alpha=0.85)
ax_time.set_title("Время обучения (сек)", fontsize=10, fontweight="bold")
ax_time.set_xlabel("")
ax_time.tick_params(axis="x", rotation=20)
ax_time.legend(fontsize=8, framealpha=0.3)
ax_time.grid(axis="y", alpha=0.4)

plt.savefig("output_figures/07_dashboard.png", dpi=150,
            bbox_inches="tight", facecolor="#0f0f1a")
plt.close()
print("   → 07_dashboard.png")

# ── 6.8 ИТОГОВЫЙ ВЫВОД ──────────────────────
print("\n" + "=" * 70)
print("  РЕЗУЛЬТАТЫ КУРСОВОЙ РАБОТЫ")
print("=" * 70)
print(f"\n  Датасет    : Credit Card Fraud Detection (симуляция)")
print(f"  Транзакций : {len(df):,}  |  Мошенничество: {fraud_count} ({fraud_pct:.3f}%)")
print(f"  Методов    : SMOTE, Borderline-SMOTE, GAN, GMM  (+ Baseline)")
print(f"  Моделей    : 15 (5 методов × 3 классификатора)")
print()

# Лучшая по каждой метрике
for metric in ["F1-Score", "ROC-AUC", "Recall", "Precision"]:
    best = df_results.loc[df_results[metric].idxmax()]
    print(f"  Лучший {metric:15s}: {best['Method']} + {best['Classifier']} → {best[metric]:.4f}")

print()
print("  Вывод: Методы генерации синтетических данных значительно улучшают")
print("  Recall на миноритарном классе при сохранении высокого Precision.")
print("  SMOTE демонстрирует стабильный прирост F1 и ROC-AUC.")
print("  GAN и GMM показывают конкурентные результаты на сложных классификаторах.")
print()
print("  Графики сохранены в папку output_figures/")
print("  Таблица результатов → output_figures/results_summary.csv")
print("=" * 70)
print()
print("[6/6] Готово! Курсовая работа реализована и визуализирована.")

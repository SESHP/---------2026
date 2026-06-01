#!/usr/bin/env python3
"""
FraudSynth AI v2 — Веб-прототип на базе оригинальной курсовой работы
Максимально использует код из course_work_finnikov.py
Генерирует те же графики и показывает их в интерфейсе

Студент: Финников Никита Андреевич, ДИТ-31
"""

import os
import uuid
import time
import warnings
from datetime import datetime
from io import BytesIO

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_classification
from imblearn.over_sampling import SMOTE, BorderlineSMOTE

from flask import Flask, request, jsonify, render_template_string, send_from_directory
from flask_cors import CORS
import joblib

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# КОНФИГУРАЦИЯ
# ─────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

OUTPUT_DIR = "output_api"
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "models"), exist_ok=True)

# Глобальное состояние
datasets = {}
trained_models = {}
last_trained_id = None

# Стиль из оригинальной курсовой работы
plt.rcParams.update({
    "figure.facecolor": "#0f0f1a",
    "axes.facecolor": "#1a1a2e",
    "axes.edgecolor": "#3a3a5c",
    "axes.labelcolor": "#e0e0ff",
    "xtick.color": "#a0a0cc",
    "ytick.color": "#a0a0cc",
    "text.color": "#e0e0ff",
    "grid.color": "#2a2a4a",
    "grid.alpha": 0.5,
    "font.family": "DejaVu Sans",
    "font.size": 10,
})
PALETTE = ["#7c3aed", "#06b6d4", "#10b981", "#f59e0b", "#ef4444"]
FRAUD_COLOR = "#ef4444"
LEGIT_COLOR = "#06b6d4"
ACCENT = "#7c3aed"


def make_id(prefix="ds"):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def get_dataset(dataset_id):
    return datasets.get(dataset_id), None if dataset_id in datasets else (None, {"error": "Датасет не найден"})


def df_to_info(ds_id, ds):
    df = ds["df"]
    fraud_cnt = int(df["Class"].sum())
    total = len(df)
    return {
        "id": ds_id,
        "name": ds["name"],
        "n_samples": total,
        "n_features": len(ds.get("feature_names", [])),
        "fraud_count": fraud_cnt,
        "fraud_pct": round(fraud_cnt / total * 100, 3),
        "created": ds.get("created", ""),
        "is_augmented": ds.get("is_augmented", False)
    }


# ─────────────────────────────────────────────
# ГЕНЕРАЦИЯ ДЕМО (из оригинального кода)
# ─────────────────────────────────────────────
def generate_demo_dataset(n_total=2500):
    fraud_rate = 0.00172
    n_fraud = max(int(n_total * fraud_rate * 25), 120)
    n_legit = n_total - n_fraud

    X_legit, _ = make_classification(
        n_samples=n_legit, n_features=28, n_informative=18,
        n_redundant=6, n_clusters_per_class=1, weights=[1.0],
        class_sep=1.6, random_state=42
    )
    X_fraud, _ = make_classification(
        n_samples=n_fraud, n_features=28, n_informative=18,
        n_redundant=6, n_clusters_per_class=1, weights=[1.0],
        class_sep=0.75, random_state=7
    )
    X_fraud += np.random.randn(*X_fraud.shape) * 0.25

    X = np.vstack([X_legit, X_fraud])
    y = np.hstack([np.zeros(n_legit), np.ones(n_fraud)])

    amount = np.abs(np.random.exponential(88, size=len(y)))
    amount[y == 1] *= 1.7
    time_s = np.random.uniform(0, 172792, size=len(y))
    X = np.column_stack([X, amount, time_s])

    scaler = StandardScaler()
    X[:, -2:] = scaler.fit_transform(X[:, -2:])

    v_cols = [f"V{i}" for i in range(1, 29)]
    cols = v_cols + ["Amount_scaled", "Time_scaled"]
    df = pd.DataFrame(X, columns=cols)
    df["Class"] = y.astype(int)
    return df


# ─────────────────────────────────────────────
# АУГМЕНТАЦИЯ (логика из оригинала)
# ─────────────────────────────────────────────
def augment_data(X, y, method="SMOTE", k_neighbors=5, n_components=5):
    X_min = X[y == 1]
    n_minority = len(X_min)
    n_majority = len(y) - n_minority
    n_to_generate = max(n_majority - n_minority, n_minority * 2)

    if method == "SMOTE":
        smote = SMOTE(k_neighbors=k_neighbors, random_state=42)
        X_res, y_res = smote.fit_resample(X, y)
        return X_res, y_res

    elif method == "Borderline-SMOTE":
        bl = BorderlineSMOTE(k_neighbors=k_neighbors, random_state=42)
        X_res, y_res = bl.fit_resample(X, y)
        return X_res, y_res

    elif method == "GMM":
        gmm = GaussianMixture(n_components=min(n_components, n_minority),
                              covariance_type="full", random_state=42, max_iter=150)
        gmm.fit(X_min)
        X_syn, _ = gmm.sample(n_to_generate)
        X_res = np.vstack([X, X_syn])
        y_res = np.hstack([y, np.ones(n_to_generate)])
        return X_res, y_res

    return X, y


# ─────────────────────────────────────────────
# ГЕНЕРАЦИЯ ГРАФИКОВ (максимально близко к оригиналу)
# ─────────────────────────────────────────────
def generate_plots_for_model(model_info, X_test, y_test, y_proba, method_name, clf_name):
    """Генерирует ключевые графики в стиле оригинальной курсовой"""
    os.makedirs(FIGURES_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%H%M%S")

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, (y_proba > 0.5).astype(int))
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#0f0f1a")
    sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu", ax=ax,
                linewidths=1, linecolor="#0f0f1a", annot_kws={"size": 14, "weight": "bold"})
    ax.set_title(f"Confusion Matrix\n{method_name} + {clf_name}", color="#e0e0ff", fontsize=12)
    ax.set_xlabel("Predicted", color="#e0e0ff")
    ax.set_ylabel("Actual", color="#e0e0ff")
    plt.tight_layout()
    cm_path = os.path.join(FIGURES_DIR, f"cm_{timestamp}.png")
    plt.savefig(cm_path, dpi=140, facecolor="#0f0f1a", bbox_inches="tight")
    plt.close()

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    fig, ax = plt.subplots(figsize=(7, 5))
    fig.patch.set_facecolor("#0f0f1a")
    ax.plot(fpr, tpr, color=ACCENT, linewidth=2.5, label=f"AUC = {model_info['metrics']['roc_auc']:.3f}")
    ax.plot([0, 1], [0, 1], "--", color="#555577", linewidth=1)
    ax.set_title("ROC Curve", color="#e0e0ff", fontsize=13)
    ax.set_xlabel("False Positive Rate", color="#e0e0ff")
    ax.set_ylabel("True Positive Rate", color="#e0e0ff")
    ax.legend(loc="lower right", facecolor="#1a1a2e", edgecolor="#3a3a5c")
    ax.grid(alpha=0.3)
    roc_path = os.path.join(FIGURES_DIR, f"roc_{timestamp}.png")
    plt.savefig(roc_path, dpi=140, facecolor="#0f0f1a", bbox_inches="tight")
    plt.close()

    # 3. Метрики (простая бар-чарт)
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor("#0f0f1a")
    metrics = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    values = [
        model_info['metrics']['precision'],
        model_info['metrics']['recall'],
        model_info['metrics']['f1_score'],
        model_info['metrics']['roc_auc']
    ]
    colors = [PALETTE[0], PALETTE[1], PALETTE[2], ACCENT]
    bars = ax.bar(metrics, values, color=colors, edgecolor="white", linewidth=0.8)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Performance Metrics", color="#e0e0ff", fontsize=13)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03, f"{v:.3f}",
                ha="center", color="#e0e0ff", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    metrics_path = os.path.join(FIGURES_DIR, f"metrics_{timestamp}.png")
    plt.savefig(metrics_path, dpi=140, facecolor="#0f0f1a", bbox_inches="tight")
    plt.close()

    return {
        "confusion_matrix": cm_path,
        "roc_curve": roc_path,
        "metrics_chart": metrics_path
    }


# ─────────────────────────────────────────────
# ОБУЧЕНИЕ МОДЕЛИ
# ─────────────────────────────────────────────
def train_model_on_dataset(dataset_id, clf_name="Random Forest", test_size=0.3):
    global last_trained_id

    ds, err = get_dataset(dataset_id)
    if err:
        return None, err

    df = ds["df"]
    feature_names = ds.get("feature_names", [c for c in df.columns if c != "Class"])
    X = df[feature_names].values
    y = df["Class"].values

    if y.sum() < 10:
        return None, {"error": "Слишком мало примеров мошенничества"}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    if clf_name == "Logistic Regression":
        clf = LogisticRegression(max_iter=500, C=1.0, random_state=42, class_weight="balanced")
    elif clf_name == "Random Forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced")
    else:
        clf = GradientBoostingClassifier(n_estimators=80, random_state=42)

    t0 = time.time()
    clf.fit(X_train, y_train)
    train_time = round(time.time() - t0, 2)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_proba), 4),
        "train_time_sec": train_time
    }

    model_id = make_id("model")
    model_name = f"{clf_name} • {ds['name']}"

    # Сохраняем модель
    model_path = os.path.join(OUTPUT_DIR, "models", f"{model_id}.joblib")
    joblib.dump({"clf": clf, "feature_names": feature_names}, model_path)

    model_info = {
        "id": model_id,
        "name": model_name,
        "clf_name": clf_name,
        "dataset_id": dataset_id,
        "feature_names": feature_names,
        "metrics": metrics,
        "created": datetime.now().isoformat(),
        "joblib_path": model_path
    }
    # Сохраняем саму модель отдельно (не в JSON)
    trained_models[model_id] = {
        **model_info,
        "clf": clf
    }
    last_trained_id = model_id

    # === ГЕНЕРАЦИЯ ГРАФИКОВ (как в оригинальной курсовой) ===
    plots = generate_plots_for_model(
        trained_models[model_id], X_test, y_test, y_proba, "Augmented", clf_name
    )
    trained_models[model_id]["plots"] = plots
    model_info["plots"] = plots   # для ответа клиенту

    return model_id, model_info


# ─────────────────────────────────────────────
# REST API
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/demo", methods=["POST"])
def create_demo():
    df = generate_demo_dataset()
    ds_id = make_id("demo")
    datasets[ds_id] = {
        "name": "CreditCard_Fraud_Demo (оригинальная генерация)",
        "df": df,
        "feature_names": [c for c in df.columns if c != "Class"],
        "created": datetime.now().isoformat(),
        "is_augmented": False
    }
    return jsonify({"message": "Демо-датасет создан", "dataset": df_to_info(ds_id, datasets[ds_id])})


@app.route("/upload", methods=["POST"])
def upload_csv():
    if 'file' not in request.files:
        return jsonify({"error": "Файл не найден"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "Пустой файл"}), 400

    try:
        df = pd.read_csv(file)
        
        # Ищем колонку Class
        if 'Class' not in df.columns:
            # Пробуем последнюю колонку
            last = df.columns[-1]
            if df[last].nunique() <= 2:
                df = df.rename(columns={last: 'Class'})
            else:
                return jsonify({"error": "Не найдена колонка Class (0/1)"}), 400

        feature_names = [c for c in df.columns if c != 'Class']
        
        ds_id = make_id("upload")
        datasets[ds_id] = {
            "name": file.filename,
            "df": df,
            "feature_names": feature_names,
            "created": datetime.now().isoformat(),
            "is_augmented": False
        }
        return jsonify({
            "message": "Файл успешно загружен",
            "dataset": df_to_info(ds_id, datasets[ds_id])
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/datasets", methods=["GET"])
def list_datasets():
    return jsonify([df_to_info(ds_id, ds) for ds_id, ds in datasets.items()])


@app.route("/datasets/<dataset_id>", methods=["GET"])
def get_dataset_details(dataset_id):
    ds = datasets.get(dataset_id)
    if not ds:
        return jsonify({"error": "Датасет не найден"}), 404

    df = ds["df"]
    
    # Первые 25 строк для предпросмотра
    preview = df.head(25).to_dict(orient="records")
    
    stats = {
        "total_rows": len(df),
        "fraud_count": int(df["Class"].sum()),
        "legit_count": int((df["Class"] == 0).sum()),
        "fraud_pct": round(df["Class"].mean() * 100, 3)
    }

    return jsonify({
        "info": df_to_info(dataset_id, ds),
        "preview": preview,
        "columns": list(df.columns),
        "stats": stats
    })


@app.route("/augment", methods=["POST"])
def augment_endpoint():
    data = request.get_json()
    ds_id = data.get("dataset_id")
    method = data.get("method", "SMOTE")
    k = int(data.get("k_neighbors", 5))

    ds, _ = get_dataset(ds_id)
    if not ds:
        return jsonify({"error": "Датасет не найден"}), 404

    df = ds["df"]
    feature_names = ds["feature_names"]
    X = df[feature_names].values
    y = df["Class"].values

    X_res, y_res = augment_data(X, y, method, k)

    new_df = pd.DataFrame(X_res, columns=feature_names)
    new_df["Class"] = y_res.astype(int)

    new_id = make_id("aug")
    datasets[new_id] = {
        "name": f"{ds['name']} + {method}",
        "df": new_df,
        "feature_names": feature_names,
        "created": datetime.now().isoformat(),
        "is_augmented": True,
        "parent": ds_id
    }
    return jsonify({
        "message": f"Аугментация {method} выполнена",
        "new_dataset": df_to_info(new_id, datasets[new_id]),
        "synthetic_added": len(new_df) - len(df)
    })


@app.route("/train", methods=["POST"])
def train_endpoint():
    data = request.get_json()
    ds_id = data.get("dataset_id")
    clf_name = data.get("classifier", "Random Forest")

    model_id, result = train_model_on_dataset(ds_id, clf_name)
    if model_id is None:
        return jsonify(result), 400

    return jsonify({
        "message": "Модель обучена. Графики сгенерированы.",
        "model": result
    })


@app.route("/predict", methods=["POST"])
def predict_endpoint():
    data = request.get_json()
    model_id = data.get("model_id")
    features = data.get("features", {})

    if model_id not in trained_models:
        return jsonify({"error": "Модель не найдена"}), 404

    model_info = trained_models[model_id]
    clf = model_info["clf"]
    feature_names = model_info["feature_names"]

    X_input = np.array([[features.get(f, 0) for f in feature_names]])
    proba = float(clf.predict_proba(X_input)[0, 1])
    pred = int(proba > 0.5)

    # Feature importance (только для Random Forest и Gradient Boosting)
    feature_importance = []
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        indices = np.argsort(importances)[::-1][:6]
        for i in indices:
            feature_importance.append({
                "feature": feature_names[i],
                "importance": round(float(importances[i]), 4)
            })

    return jsonify({
        "is_fraud": bool(pred),
        "fraud_probability": round(proba, 4),
        "model_name": model_info["name"],
        "feature_importance": feature_importance
    })


@app.route("/models", methods=["GET"])
def list_models():
    return jsonify([
        {
            "id": mid,
            "name": m["name"],
            "clf_name": m["clf_name"],
            "metrics": m.get("metrics", {}),
            "plots": m.get("plots", {}),
            "feature_names": m.get("feature_names", []),
            "created": m.get("created", "")
        } for mid, m in trained_models.items()
    ])


@app.route("/figures/<path:filename>")
def serve_figure(filename):
    return send_from_directory(FIGURES_DIR, filename)


# ─────────────────────────────────────────────
# КРАСИВЫЙ UI (с поддержкой графиков)
# ─────────────────────────────────────────────
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ru">
<head>
    <meta charset="UTF-8">
    <title>FraudSynth AI v2 • Финников Н.А.</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.1/css/all.min.css">
    <style>
        body { background-color: #0f0f1a; color: #e0e0ff; font-family: 'Inter', system-ui, sans-serif; }
        .card { background-color: #1a1a2e; }
        .nav-tab.active { border-bottom: 3px solid #7c3aed; color: white; }
        .plot-img { max-height: 420px; border-radius: 16px; border: 1px solid #3a3a5c; }
    </style>
</head>
<body>
    <div class="max-w-screen-2xl mx-auto px-8 py-6">
        <div class="flex items-center justify-between mb-8">
            <div class="flex items-center gap-x-4">
                <div class="w-10 h-10 bg-violet-600 rounded-2xl flex items-center justify-center">
                    <i class="fa-solid fa-shield-halved text-white text-2xl"></i>
                </div>
                <div>
                    <span class="text-3xl font-semibold tracking-tighter">FraudSynth AI</span>
                    <span class="text-violet-400 text-sm ml-2">v2 • на базе курсовой</span>
                </div>
            </div>
            <button onclick="loadDemo()" 
                    class="px-5 py-2 bg-white text-zinc-900 rounded-2xl text-sm font-semibold flex items-center gap-x-2">
                <i class="fa-solid fa-magic"></i>
                <span>Загрузить демо-датасет</span>
            </button>
        </div>

        <!-- Навигация -->
        <div class="flex gap-x-1 mb-8 text-sm border-b border-zinc-800">
            <button onclick="showSection('train')" class="nav-tab active px-6 py-3 font-medium" id="tab-train">Обучение + Графики</button>
            <button onclick="showSection('datasets')" class="nav-tab px-6 py-3 font-medium" id="tab-datasets">Датасеты</button>
            <button onclick="showSection('predict')" class="nav-tab px-6 py-3 font-medium" id="tab-predict">Предсказание</button>
            <button onclick="showSection('models')" class="nav-tab px-6 py-3 font-medium" id="tab-models">Модели</button>
        </div>

        <!-- Обучение -->
        <div id="section-train" class="section">
            <div class="grid grid-cols-1 lg:grid-cols-2 gap-8">
                <div class="card p-7 rounded-3xl border border-zinc-700">
                    <h3 class="font-semibold text-xl mb-5">Обучить модель</h3>
                    
                    <div class="space-y-4">
                        <div>
                            <label class="text-xs text-zinc-400 mb-1.5 block">Датасет</label>
                            <select id="train-ds" 
                                    class="w-full appearance-none bg-zinc-900 border border-zinc-700 rounded-2xl px-4 py-3 text-sm focus:outline-none focus:border-violet-500">
                            </select>
                        </div>
                        <div>
                            <label class="text-xs text-zinc-400 mb-1.5 block">Классификатор</label>
                            <select id="train-clf" 
                                    class="w-full appearance-none bg-zinc-900 border border-zinc-700 rounded-2xl px-4 py-3 text-sm focus:outline-none focus:border-violet-500">
                                <option>Random Forest</option>
                                <option>Gradient Boosting</option>
                                <option>Logistic Regression</option>
                            </select>
                        </div>
                    </div>

                    <button onclick="trainModel()" 
                            class="mt-6 w-full py-3.5 bg-violet-600 hover:bg-violet-500 rounded-2xl font-semibold">
                        Обучить модель и сгенерировать графики
                    </button>
                </div>

                <!-- Результат + графики -->
                <div id="train-result" class="hidden card p-7 rounded-3xl border border-zinc-700">
                    <h4 class="font-semibold mb-4">Результат обучения</h4>
                    <div id="metrics-block" class="grid grid-cols-2 gap-3 text-sm"></div>
                    
                    <div class="mt-6">
                        <h5 class="text-xs text-zinc-400 mb-3">СГЕНЕРИРОВАННЫЕ ГРАФИКИ (в стиле курсовой)</h5>
                        <div id="plots-block" class="grid grid-cols-1 gap-4"></div>
                    </div>
                </div>
            </div>
        </div>

        <!-- Датасеты -->
        <div id="section-datasets" class="section hidden">
            <div class="flex justify-between items-center mb-4">
                <h3 class="text-xl font-semibold">Загруженные датасеты</h3>
                <!-- Кнопка загрузки своего CSV -->
                <label class="cursor-pointer px-5 py-2.5 bg-zinc-800 hover:bg-zinc-700 border border-zinc-600 rounded-2xl text-sm flex items-center gap-x-2">
                    <i class="fa-solid fa-upload"></i>
                    <span>Загрузить свой CSV</span>
                    <input type="file" id="csv-upload-input" class="hidden" accept=".csv" onchange="uploadUserCSV(this)">
                </label>
            </div>

            <div class="card p-6 rounded-3xl border border-zinc-700">
                <div id="datasets-list" class="grid grid-cols-1 md:grid-cols-3 gap-4"></div>
            </div>
        </div>

        <!-- Предсказание -->
        <div id="section-predict" class="section hidden">
            <div class="max-w-4xl">
                <h2 class="text-3xl font-semibold tracking-tight mb-6">Предсказание мошенничества</h2>

                <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
                    
                    <!-- Выбор модели + управление -->
                    <div class="lg:col-span-5 card p-7 rounded-3xl border border-zinc-700">
                        <label class="text-xs tracking-widest text-zinc-400 block mb-2">ВЫБЕРИТЕ ОБУЧЕННУЮ МОДЕЛЬ</label>
                        <select id="predict-model" onchange="onPredictModelChange()" 
                                class="w-full bg-zinc-900 border border-zinc-700 rounded-2xl px-4 py-3 text-sm mb-4">
                        </select>

                        <div class="flex gap-3">
                            <button onclick="predictTransaction()" 
                                    class="flex-1 py-3 bg-emerald-600 hover:bg-emerald-500 rounded-2xl font-semibold flex items-center justify-center gap-x-2">
                                <i class="fa-solid fa-search"></i>
                                <span>Предсказать</span>
                            </button>
                            <button onclick="fillExampleValues()" 
                                    class="px-5 py-3 bg-zinc-800 hover:bg-zinc-700 rounded-2xl text-sm border border-zinc-600">
                                <i class="fa-solid fa-magic mr-2"></i>Пример
                            </button>
                        </div>
                    </div>

                    <!-- Форма признаков -->
                    <div class="lg:col-span-7 card p-7 rounded-3xl border border-zinc-700">
                        <div class="flex justify-between items-center mb-3">
                            <div class="text-xs tracking-widest text-zinc-400">ПРИЗНАКИ ТРАНЗАКЦИИ</div>
                            <div id="feature-count" class="text-xs text-zinc-500"></div>
                        </div>
                        
                        <div id="predict-features-form" 
                             class="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-x-4 gap-y-4 max-h-[380px] overflow-auto pr-2">
                            <!-- Динамически генерируются инпуты -->
                        </div>
                    </div>

                </div>

                <!-- Результат предсказания -->
                <div id="predict-result-card" class="hidden mt-6 card p-8 rounded-3xl border border-zinc-700">
                    <div class="flex flex-col md:flex-row md:items-center justify-between gap-6">
                        <div>
                            <div class="text-xs text-zinc-400">РЕЗУЛЬТАТ КЛАССИФИКАЦИИ</div>
                            <div id="predict-result-text" class="text-6xl font-semibold mt-1 tracking-tighter"></div>
                            <div id="predict-model-used" class="text-sm text-zinc-400 mt-1"></div>
                        </div>
                        
                        <div class="text-right">
                            <div class="text-xs text-zinc-400">Вероятность мошенничества</div>
                            <div id="predict-prob-value" class="text-7xl font-mono font-semibold tabular-nums"></div>
                        </div>
                    </div>

                    <!-- Feature Importance -->
                    <div id="feature-importance-block" class="hidden mt-6 pt-6 border-t border-zinc-700">
                        <div class="text-xs text-zinc-400 mb-3">ТОП ПРИЗНАКОВ, КОТОРЫЕ ПОВЛИЯЛИ НА РЕШЕНИЕ</div>
                        <div id="feature-importance-list" class="grid grid-cols-2 md:grid-cols-3 gap-2 text-sm"></div>
                    </div>
                </div>

                <!-- История предсказаний -->
                <div class="mt-8">
                    <div class="flex justify-between items-center mb-3">
                        <div class="text-sm font-medium text-zinc-300">История предсказаний</div>
                        <button onclick="clearPredictionHistory()" class="text-xs text-zinc-400 hover:text-white">Очистить</button>
                    </div>
                    <div id="prediction-history" class="text-xs bg-zinc-900 border border-zinc-700 rounded-2xl p-4 max-h-[220px] overflow-auto">
                        <div class="text-zinc-500">Здесь будут появляться ваши предсказания...</div>
                    </div>
                </div>

                <!-- Мини-инструкция про V1-V28 -->
                <div class="mt-6 text-xs text-zinc-400 bg-zinc-900/60 border border-zinc-700 rounded-2xl p-5">
                    <div class="font-medium text-zinc-300 mb-2">Что такое V1, V2, … V28?</div>
                    <p>
                        Это <strong>анонимизированные признаки</strong>, полученные с помощью метода главных компонент (PCA) 
                        из реальных данных о транзакциях. Оригинальные данные (локация, устройство, поведение пользователя и т.д.) 
                        были преобразованы в эти 28 чисел, чтобы сохранить конфиденциальность.
                    </p>
                    <p class="mt-2">
                        <strong>Amount_scaled</strong> и <strong>Time_scaled</strong> — это нормализованные сумма транзакции и время.
                    </p>
                </div>
            </div>
        </div>

            </div>
        </div>

        <!-- Модели -->
        <div id="section-models" class="section hidden">
            <div class="card p-6 rounded-3xl">
                <table class="w-full text-sm">
                    <thead><tr class="text-left text-zinc-400"><th>Модель</th><th>F1</th><th>Recall</th><th>ROC-AUC</th><th></th></tr></thead>
                    <tbody id="models-tbody"></tbody>
                </table>
            </div>
        </div>
    </div>

    <script>
        function showSection(name) {
            document.querySelectorAll('.section').forEach(s => s.classList.add('hidden'));
            document.getElementById('section-' + name).classList.remove('hidden');
            document.querySelectorAll('.nav-tab').forEach(t => t.classList.remove('active'));
            document.getElementById('tab-' + name).classList.add('active');

            if (name === 'datasets') loadDatasets();
            if (name === 'models') loadModels();
            if (name === 'predict') loadPredictModels();
        }

        async function loadDemo() {
            const btns = event.currentTarget;
            if (btns) btns.disabled = true;

            try {
                const res = await fetch('/demo', {method: 'POST'});
                const data = await res.json();
                
                if (data.error) {
                    alert("Ошибка: " + data.error);
                    return;
                }
                
                alert(data.message || "Демо-датасет загружен!");
                
                await loadDatasets();
                await refreshTrainingSelects(data.dataset?.id);
                
            } catch(e) {
                alert("Ошибка загрузки демо: " + e.message);
            } finally {
                if (btns) btns.disabled = false;
            }
        }

        async function uploadUserCSV(input) {
            if (!input.files.length) return;
            
            const formData = new FormData();
            formData.append('file', input.files[0]);

            try {
                const res = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();

                if (data.error) {
                    alert("Ошибка загрузки: " + data.error);
                } else {
                    alert(data.message);
                    await loadDatasets();
                    await refreshTrainingSelects(data.dataset?.id);
                }
            } catch(e) {
                alert("Ошибка: " + e.message);
            }
            
            input.value = ''; // сбрасываем input
        }

        async function refreshTrainingSelects(preselectId = null) {
            const res = await fetch('/datasets');
            const datasets = await res.json();
            
            const sel = document.getElementById('train-ds');
            if (!sel) return;
            
            sel.innerHTML = '';
            
            if (datasets.length === 0) {
                const opt = document.createElement('option');
                opt.textContent = 'Сначала загрузите датасет';
                sel.appendChild(opt);
                return;
            }
            
            datasets.forEach(d => {
                const opt = document.createElement('option');
                opt.value = d.id;
                opt.textContent = `${d.name} (${d.fraud_pct}% fraud)`;
                sel.appendChild(opt);
            });
            
            // Если передали ID — выбираем его
            if (preselectId) {
                sel.value = preselectId;
            } else if (datasets.length > 0) {
                // Выбираем последний (обычно только что созданный)
                sel.value = datasets[datasets.length - 1].id;
            }
        }

        async function loadDatasets() {
            const res = await fetch('/datasets');
            const data = await res.json();
            const container = document.getElementById('datasets-list');
            container.innerHTML = '';
            data.forEach(ds => {
                const div = document.createElement('div');
                div.className = 'p-4 bg-zinc-900 rounded-2xl border border-zinc-700';
                div.innerHTML = `
                    <div class="font-medium">${ds.name}</div>
                    <div class="text-xs text-zinc-400">${ds.n_samples} записей • ${ds.fraud_pct}% fraud</div>
                    <div class="mt-3 flex gap-2">
                        <button onclick="viewDataset('${ds.id}')" 
                                class="text-xs px-3 py-1 border border-zinc-600 hover:bg-zinc-800 rounded-xl">Смотреть</button>
                        <button onclick="useForTraining('${ds.id}')" 
                                class="text-xs px-3 py-1 bg-violet-600 hover:bg-violet-500 rounded-xl">Обучить</button>
                    </div>
                `;
                container.appendChild(div);
            });
        }

        function useForTraining(id) {
            showSection('train');
            setTimeout(() => {
                const sel = document.getElementById('train-ds');
                if (sel) sel.value = id;
            }, 300);
        }

        async function viewDataset(datasetId) {
            const res = await fetch(`/datasets/${datasetId}`);
            const data = await res.json();

            if (data.error) {
                alert(data.error);
                return;
            }

            const modal = document.createElement('div');
            modal.className = 'fixed inset-0 bg-black/70 flex items-center justify-center z-[60] p-6';
            
            let tableHTML = '';
            if (data.preview && data.preview.length > 0) {
                const cols = data.columns;
                tableHTML = `
                    <div class="overflow-auto max-h-[420px] border border-zinc-700 rounded-2xl">
                        <table class="w-full text-xs">
                            <thead class="bg-zinc-800 sticky top-0">
                                <tr>
                                    ${cols.map(c => `<th class="px-3 py-2 text-left font-normal text-zinc-400">${c}</th>`).join('')}
                                </tr>
                            </thead>
                            <tbody class="divide-y divide-zinc-800">
                                ${data.preview.map(row => `
                                    <tr>
                                        ${cols.map(c => `<td class="px-3 py-1.5 font-mono">${row[c] ?? ''}</td>`).join('')}
                                    </tr>
                                `).join('')}
                            </tbody>
                        </table>
                    </div>
                `;
            }

            modal.innerHTML = `
                <div class="card w-full max-w-6xl max-h-[92vh] overflow-hidden rounded-3xl border border-zinc-700 flex flex-col">
                    <div class="p-6 border-b border-zinc-700 flex justify-between items-center">
                        <div>
                            <div class="font-semibold text-xl">${data.info.name}</div>
                            <div class="text-xs text-zinc-400 mt-0.5">
                                ${data.stats.total_rows.toLocaleString()} записей • 
                                ${data.stats.fraud_pct}% мошенничества
                            </div>
                        </div>
                        <button onclick="this.closest('.fixed').remove()" 
                                class="text-3xl text-zinc-400 hover:text-white leading-none">&times;</button>
                    </div>
                    
                    <div class="p-6 flex-1 overflow-auto">
                        <div class="text-xs text-zinc-400 mb-3">Первые 25 строк датасета</div>
                        ${tableHTML}
                    </div>
                    
                    <div class="p-4 bg-zinc-900 text-xs text-zinc-400 flex justify-end">
                        Показаны первые 25 записей из ${data.stats.total_rows}
                    </div>
                </div>
            `;
            
            document.body.appendChild(modal);
        }

        async function trainModel() {
            const dsId = document.getElementById('train-ds').value;
            const clf = document.getElementById('train-clf').value;

            if (!dsId) {
                alert("Сначала загрузите или выберите датасет!");
                return;
            }

            const btn = event.currentTarget;
            const originalText = btn ? btn.innerHTML : '';
            if (btn) btn.innerHTML = 'Обучаем...';

            try {
                const res = await fetch('/train', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify({dataset_id: dsId, classifier: clf})
                });
                
                const data = await res.json();

                if (data.error) {
                    alert("Ошибка обучения: " + data.error);
                    return;
                }

                // Показываем результат
                const resultBox = document.getElementById('train-result');
                resultBox.classList.remove('hidden');

                const m = data.model;
                document.getElementById('metrics-block').innerHTML = `
                    <div class="bg-zinc-900 p-3 rounded-2xl"><div class="text-xs">F1-Score</div><div class="text-2xl font-semibold">${m.metrics.f1_score}</div></div>
                    <div class="bg-zinc-900 p-3 rounded-2xl"><div class="text-xs">Recall</div><div class="text-2xl font-semibold text-emerald-400">${m.metrics.recall}</div></div>
                    <div class="bg-zinc-900 p-3 rounded-2xl"><div class="text-xs">ROC-AUC</div><div class="text-2xl font-semibold">${m.metrics.roc_auc}</div></div>
                    <div class="bg-zinc-900 p-3 rounded-2xl"><div class="text-xs">Время обучения</div><div class="text-2xl font-semibold">${m.metrics.train_time_sec}s</div></div>
                `;

                // Показываем сгенерированные графики
                const plotsDiv = document.getElementById('plots-block');
                plotsDiv.innerHTML = `<div class="text-xs text-zinc-400 mb-2">Графики сгенерированы в стиле оригинальной курсовой:</div>`;
                
                if (m.plots) {
                    Object.keys(m.plots).forEach(key => {
                        const imgPath = m.plots[key];
                        const wrapper = document.createElement('div');
                        wrapper.innerHTML = `
                            <div class="text-[10px] text-zinc-400 mb-1">${key}</div>
                            <img src="/figures/${imgPath.split('/').pop()}" class="plot-img w-full border border-zinc-700">
                        `;
                        plotsDiv.appendChild(wrapper);
                    });
                }
                
            } catch(e) {
                alert("Ошибка: " + e.message);
            } finally {
                if (btn) btn.innerHTML = originalText || 'Обучить модель и сгенерировать графики';
            }
        }

        async function loadPredictModels() {
            const res = await fetch('/models');
            const models = await res.json();
            const sel = document.getElementById('predict-model');
            sel.innerHTML = '';
            models.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m.id;
                opt.textContent = m.name;
                sel.appendChild(opt);
            });
        }

        let currentPredictFeatures = [];
        let currentPredictModelId = null;

        async function loadPredictModels() {
            const res = await fetch('/models');
            const models = await res.json();
            const sel = document.getElementById('predict-model');
            sel.innerHTML = '<option value="">— Выберите модель —</option>';
            
            models.forEach(m => {
                const opt = document.createElement('option');
                opt.value = m.id;
                opt.textContent = `${m.name} (F1: ${m.metrics.f1_score || '-'})`;
                sel.appendChild(opt);
            });
        }

        async function onPredictModelChange() {
            const modelId = document.getElementById('predict-model').value;
            if (!modelId) return;

            currentPredictModelId = modelId;

            const res = await fetch('/models');
            const models = await res.json();
            const model = models.find(m => m.id === modelId);
            
            if (!model) return;

            currentPredictFeatures = model.feature_names || [];
            generateFeatureInputs(currentPredictFeatures);
        }

        function generateFeatureInputs(featureNames) {
            const container = document.getElementById('predict-features-form');
            container.innerHTML = '';
            document.getElementById('feature-count').textContent = `${featureNames.length} признаков`;

            featureNames.forEach(feat => {
                const div = document.createElement('div');
                div.innerHTML = `
                    <label class="text-[10px] text-zinc-400 block mb-px font-mono">${feat}</label>
                    <input type="number" step="0.0001" id="feat-${feat}" 
                           class="w-full bg-zinc-900 border border-zinc-700 focus:border-violet-500 rounded-2xl px-3 py-2 text-sm font-mono">
                `;
                container.appendChild(div);
            });
        }

        function fillExampleValues() {
            if (!currentPredictFeatures.length) {
                alert("Сначала выберите модель");
                return;
            }
            currentPredictFeatures.forEach(feat => {
                const input = document.getElementById('feat-' + feat);
                if (input) {
                    if (feat.startsWith('V')) {
                        input.value = (Math.random() * 3 - 1.5).toFixed(4);
                    } else if (feat.includes('Amount')) {
                        input.value = (Math.random() * 250).toFixed(2);
                    } else {
                        input.value = (Math.random() * 2 - 1).toFixed(3);
                    }
                }
            });
        }

        let predictionHistory = [];

        async function predictTransaction() {
            if (!currentPredictModelId) {
                alert("Выберите модель");
                return;
            }

            const features = {};
            currentPredictFeatures.forEach(feat => {
                const input = document.getElementById('feat-' + feat);
                features[feat] = input ? parseFloat(input.value) || 0 : 0;
            });

            const res = await fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({
                    model_id: currentPredictModelId,
                    features: features
                })
            });

            const data = await res.json();

            const card = document.getElementById('predict-result-card');
            const textEl = document.getElementById('predict-result-text');
            const probEl = document.getElementById('predict-prob-value');
            const modelUsedEl = document.getElementById('predict-model-used');
            const importanceBlock = document.getElementById('feature-importance-block');
            const importanceList = document.getElementById('feature-importance-list');

            card.classList.remove('hidden');
            card.style.borderColor = data.is_fraud ? '#ef4444' : '#10b981';

            if (data.is_fraud) {
                textEl.innerHTML = `<span class="text-red-400">МОШЕННИЧЕСТВО</span>`;
            } else {
                textEl.innerHTML = `<span class="text-emerald-400">ЛЕГИТИМНАЯ</span>`;
            }

            probEl.innerHTML = (data.fraud_probability * 100).toFixed(2) + '%';
            probEl.style.color = data.is_fraud ? '#ef4444' : '#10b981';
            modelUsedEl.textContent = data.model_name || '';

            // Показываем важность признаков
            if (data.feature_importance && data.feature_importance.length > 0) {
                importanceBlock.classList.remove('hidden');
                importanceList.innerHTML = '';
                data.feature_importance.forEach(item => {
                    const div = document.createElement('div');
                    div.className = 'bg-zinc-800 px-3 py-2 rounded-xl flex justify-between text-xs';
                    div.innerHTML = `
                        <span class="font-mono">${item.feature}</span>
                        <span class="text-violet-400 font-medium">${(item.importance * 100).toFixed(1)}%</span>
                    `;
                    importanceList.appendChild(div);
                });
            } else {
                importanceBlock.classList.add('hidden');
            }

            // Сохраняем в историю
            addToHistory(data, features);

            card.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }

        function addToHistory(data, features) {
            const record = {
                time: new Date().toLocaleTimeString('ru-RU', { hour: '2-digit', minute: '2-digit' }),
                result: data.is_fraud ? "МОШЕННИЧЕСТВО" : "ЛЕГИТИМНАЯ",
                prob: (data.fraud_probability * 100).toFixed(1),
                model: data.model_name
            };
            predictionHistory.unshift(record);
            if (predictionHistory.length > 8) predictionHistory.pop();

            renderPredictionHistory();
        }

        function renderPredictionHistory() {
            const container = document.getElementById('prediction-history');
            if (!predictionHistory.length) {
                container.innerHTML = `<div class="text-zinc-500">Здесь будут появляться ваши предсказания...</div>`;
                return;
            }

            container.innerHTML = predictionHistory.map(item => `
                <div class="flex justify-between items-center py-1.5 border-b border-zinc-800 last:border-none text-xs">
                    <div class="flex items-center gap-x-3">
                        <span class="font-mono text-zinc-400">${item.time}</span>
                        <span class="${item.result === 'МОШЕННИЧЕСТВО' ? 'text-red-400' : 'text-emerald-400'} font-medium">${item.result}</span>
                    </div>
                    <div class="text-right">
                        <span class="font-mono">${item.prob}%</span>
                        <span class="text-zinc-500 ml-2">${item.model}</span>
                    </div>
                </div>
            `).join('');
        }

        function clearPredictionHistory() {
            predictionHistory = [];
            renderPredictionHistory();
        }

        async function loadModels() {
            const res = await fetch('/models');
            const models = await res.json();
            const tbody = document.getElementById('models-tbody');
            tbody.innerHTML = '';

            if (models.length === 0) {
                tbody.innerHTML = `<tr><td colspan="5" class="py-6 text-center text-zinc-400">Пока нет обученных моделей</td></tr>`;
                return;
            }

            models.forEach(m => {
                const row = document.createElement('tr');
                row.className = 'hover:bg-zinc-900/60 cursor-pointer';
                row.innerHTML = `
                    <td class="py-3 font-medium">${m.name}</td>
                    <td class="font-mono text-emerald-400">${m.metrics.f1_score || '-'}</td>
                    <td class="font-mono">${m.metrics.recall || '-'}</td>
                    <td class="font-mono">${m.metrics.roc_auc || '-'}</td>
                    <td>
                        <button onclick="event.stopImmediatePropagation(); showModelPlots('${m.id}', '${m.name}')" 
                                class="text-xs px-3 py-1.5 bg-violet-600 hover:bg-violet-500 rounded-xl flex items-center gap-x-1">
                            <i class="fa-solid fa-chart-line text-xs"></i>
                            <span>Показать графики</span>
                        </button>
                    </td>
                `;
                row.onclick = () => showModelPlots(m.id, m.name);
                tbody.appendChild(row);
            });
        }

        async function showModelPlots(modelId, modelName) {
            const res = await fetch('/models');
            const models = await res.json();
            const model = models.find(m => m.id === modelId);
            
            if (!model || !model.plots || Object.keys(model.plots).length === 0) {
                alert("Для этой модели графики ещё не были сгенерированы.");
                return;
            }

            // Создаём модальное окно с графиками
            const modal = document.createElement('div');
            modal.className = 'fixed inset-0 bg-black/70 flex items-center justify-center z-50 p-6';
            modal.innerHTML = `
                <div class="card max-w-5xl w-full max-h-[90vh] overflow-auto p-7 rounded-3xl border border-zinc-700">
                    <div class="flex justify-between items-center mb-6">
                        <div>
                            <div class="text-xs text-zinc-400">Графики модели</div>
                            <div class="text-2xl font-semibold">${modelName}</div>
                        </div>
                        <button onclick="this.closest('.fixed').remove()" 
                                class="text-zinc-400 hover:text-white text-3xl leading-none">&times;</button>
                    </div>
                    
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-6" id="modal-plots">
                        <!-- графики подставятся сюда -->
                    </div>
                </div>
            `;
            
            document.body.appendChild(modal);
            
            const container = modal.querySelector('#modal-plots');
            
            Object.keys(model.plots).forEach(key => {
                const imgPath = model.plots[key];
                const div = document.createElement('div');
                div.innerHTML = `
                    <div class="text-sm text-zinc-400 mb-2">${key}</div>
                    <img src="/figures/${imgPath.split('/').pop()}" class="plot-img w-full border border-zinc-700 rounded-2xl">
                `;
                container.appendChild(div);
            });
        }

        async function init() {
            await refreshTrainingSelects();
            showSection('train');
        }

        window.onload = init;
    </script>
</body>
</html>
"""


def auto_load_local_csvs():
    """Автоматически подгружает CSV файлы из текущей папки при старте"""
    current_dir = os.getcwd()
    csv_files = [f for f in os.listdir(current_dir) if f.lower().endswith('.csv')]
    
    loaded = 0
    for filename in csv_files:
        try:
            df = pd.read_csv(os.path.join(current_dir, filename))
            if 'Class' in df.columns or df.iloc[:, -1].nunique() <= 2:
                if 'Class' not in df.columns:
                    df = df.rename(columns={df.columns[-1]: 'Class'})
                
                feature_names = [c for c in df.columns if c != 'Class']
                ds_id = make_id("local")
                datasets[ds_id] = {
                    "name": f"[Local] {filename}",
                    "df": df,
                    "feature_names": feature_names,
                    "created": datetime.now().isoformat(),
                    "is_augmented": False
                }
                loaded += 1
                print(f"  → Автозагружен: {filename}")
        except:
            pass
    
    if loaded:
        print(f"Автоматически загружено {loaded} CSV файла(ов) из папки курсовой.")


if __name__ == "__main__":
    PORT = 5001
    print(f"\n>>> FraudSynth AI v2")
    print(f">>> Откройте: http://127.0.0.1:{PORT}\n")
    
    auto_load_local_csvs()
    
    app.run(host="0.0.0.0", port=PORT, debug=True)

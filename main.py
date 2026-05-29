"""
FastAPI прототип REST API для курсовой работы
"Генерация синтетических данных для задач классификации мошеннических транзакций"

Студент: Финников Никита Андреевич, ДИТ-31
"""

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np
import io
import time
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, classification_report
)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE, BorderlineSMOTE
from sklearn.mixture import GaussianMixture

# ==================== НАСТРОЙКА ПРИЛОЖЕНИЯ ====================
app = FastAPI(
    title="Fraud Detection API",
    description="Прототип API-сервиса для обнаружения мошеннических транзакций "
                "с использованием генерации синтетических данных (SMOTE, GAN, GMM)",
    version="1.0.0"
)

# CORS (для будущего фронтенда)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ==================== ГЛОБАЛЬНОЕ ХРАНИЛИЩЕ (для прототипа) ====================
storage = {
    "datasets": {},           # filename -> DataFrame
    "augmented_data": {},     # method -> (X, y)
    "trained_models": {},     # model_id -> {"model": ..., "metrics": ..., "method": ...}
    "last_results": None
}

# ==================== PYDANTIC МОДЕЛИ ====================
class AugmentRequest(BaseModel):
    filename: str
    method: str = "SMOTE"          # SMOTE | Borderline-SMOTE | GMM | Baseline
    random_state: int = 42

class TrainRequest(BaseModel):
    filename: str
    augment_method: str = "SMOTE"
    classifier: str = "RandomForest"   # LogisticRegression | RandomForest | GradientBoosting
    test_size: float = 0.3

class PredictRequest(BaseModel):
    model_id: str
    features: List[float]              # Вектор признаков одной транзакции

class PredictionResponse(BaseModel):
    prediction: int
    probability: float
    is_fraud: bool
    message: str

# ==================== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ====================
def get_classifier(name: str):
    if name == "LogisticRegression":
        return LogisticRegression(max_iter=300, random_state=42)
    elif name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    elif name == "GradientBoosting":
        return GradientBoostingClassifier(n_estimators=100, random_state=42)
    else:
        raise HTTPException(status_code=400, detail=f"Неизвестный классификатор: {name}")

def apply_augmentation(X: np.ndarray, y: np.ndarray, method: str, random_state: int = 42):
    """Применяет выбранный метод аугментации"""
    if method == "Baseline":
        return X, y

    minority_mask = y == 1
    X_min = X[minority_mask]

    if method == "SMOTE":
        smote = SMOTE(random_state=random_state, k_neighbors=5)
        return smote.fit_resample(X, y)

    elif method == "Borderline-SMOTE":
        bl = BorderlineSMOTE(random_state=random_state, k_neighbors=5)
        return bl.fit_resample(X, y)

    elif method == "GMM":
        gmm = GaussianMixture(n_components=5, covariance_type="full", random_state=random_state, max_iter=200)
        gmm.fit(X_min)
        n_samples = int(y.sum()) * (int((y == 0).sum()) // max(int(y.sum()), 1) - 1)
        X_syn, _ = gmm.sample(max(n_samples, 100))
        X_aug = np.vstack([X, X_syn])
        y_aug = np.hstack([y, np.ones(len(X_syn))])
        return X_aug, y_aug

    else:
        raise HTTPException(status_code=400, detail=f"Метод аугментации '{method}' не поддерживается")

# ==================== ЭНДПОИНТЫ ====================

@app.get("/")
async def root():
    """Проверка работоспособности сервера"""
    return {
        "status": "ok",
        "message": "Fraud Detection API работает",
        "timestamp": datetime.now().isoformat(),
        "endpoints": ["/docs", "/upload", "/augment", "/train", "/predict"]
    }

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Загрузка CSV-файла с данными"""
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Поддерживаются только CSV-файлы")

    content = await file.read()
    try:
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка чтения CSV: {str(e)}")

    storage["datasets"][file.filename] = df

    return {
        "filename": file.filename,
        "rows": len(df),
        "columns": list(df.columns),
        "fraud_rate": float(df["Class"].mean()) if "Class" in df.columns else None,
        "message": "Файл успешно загружен"
    }

@app.get("/datasets")
async def list_datasets():
    """Список загруженных датасетов"""
    return {
        "datasets": [
            {
                "filename": name,
                "rows": len(df),
                "columns": len(df.columns),
                "fraud_count": int(df["Class"].sum()) if "Class" in df.columns else 0
            }
            for name, df in storage["datasets"].items()
        ]
    }

@app.post("/augment")
async def augment_data(request: AugmentRequest):
    """Применение метода генерации синтетических данных"""
    if request.filename not in storage["datasets"]:
        raise HTTPException(status_code=404, detail="Датасет не найден")

    df = storage["datasets"][request.filename]

    if "Class" not in df.columns:
        raise HTTPException(status_code=400, detail="В датасете отсутствует целевая колонка 'Class'")

    X = df.drop(columns=["Class"]).values
    y = df["Class"].values

    X_aug, y_aug = apply_augmentation(X, y, request.method, request.random_state)

    storage["augmented_data"][request.method] = (X_aug, y_aug)

    return {
        "method": request.method,
        "original_samples": len(y),
        "augmented_samples": len(y_aug),
        "fraud_before": int(y.sum()),
        "fraud_after": int(y_aug.sum()),
        "message": f"Аугментация методом {request.method} выполнена успешно"
    }

@app.post("/train")
async def train_model(request: TrainRequest):
    """Обучение модели на выбранном методе аугментации"""
    if request.filename not in storage["datasets"]:
        raise HTTPException(status_code=404, detail="Датасет не найден")

    df = storage["datasets"][request.filename]
    X = df.drop(columns=["Class"]).values
    y = df["Class"].values

    # Применяем аугментацию
    X_train, y_train = apply_augmentation(X, y, request.augment_method, random_state=42)

    # Разбиение (на оригинальных данных для честной оценки)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=request.test_size, random_state=42, stratify=y
    )

    # Обучаем на аугментированных данных
    model = get_classifier(request.classifier)
    model.fit(X_train, y_train)

    # Оценка на отложенной выборке
    y_pred = model.predict(X_te)
    y_proba = model.predict_proba(X_te)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_te, y_pred), 4),
        "precision": round(precision_score(y_te, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_te, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_te, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_te, y_proba), 4),
        "avg_precision": round(average_precision_score(y_te, y_proba), 4),
    }

    model_id = f"{request.augment_method}_{request.classifier}_{int(time.time())}"
    storage["trained_models"][model_id] = {
        "model": model,
        "metrics": metrics,
        "augment_method": request.augment_method,
        "classifier": request.classifier,
        "trained_at": datetime.now().isoformat()
    }
    storage["last_results"] = {
        "model_id": model_id,
        "metrics": metrics,
        "augment_method": request.augment_method,
        "classifier": request.classifier
    }

    return {
        "model_id": model_id,
        "augment_method": request.augment_method,
        "classifier": request.classifier,
        "metrics": metrics,
        "message": "Модель успешно обучена"
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictRequest):
    """Предсказание класса транзакции"""
    if request.model_id not in storage["trained_models"]:
        raise HTTPException(status_code=404, detail="Модель не найдена")

    model_info = storage["trained_models"][request.model_id]
    model = model_info["model"]

    X_input = np.array(request.features).reshape(1, -1)
    pred = int(model.predict(X_input)[0])
    proba = float(model.predict_proba(X_input)[0][1])

    return PredictionResponse(
        prediction=pred,
        probability=round(proba, 4),
        is_fraud=bool(pred == 1),
        message="Транзакция классифицирована"
    )

@app.get("/results")
async def get_results():
    """Получение результатов последнего обучения"""
    if storage["last_results"] is None:
        raise HTTPException(status_code=404, detail="Результатов пока нет")

    return storage["last_results"]

@app.get("/models")
async def list_models():
    """Список обученных моделей"""
    return {
        "models": [
            {
                "model_id": mid,
                "augment_method": info["augment_method"],
                "classifier": info["classifier"],
                "trained_at": info["trained_at"],
                "f1_score": info["metrics"]["f1_score"]
            }
            for mid, info in storage["trained_models"].items()
        ]
    }

# ==================== ЗАПУСК ====================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
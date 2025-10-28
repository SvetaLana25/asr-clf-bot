# server.py
import os
import json
import tempfile
from typing import Dict, Optional

import joblib
from fastapi import FastAPI, UploadFile, File, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from faster_whisper import WhisperModel


# ---------------------------
# Конфигурация через env
# ---------------------------
ARTIF_DIR = os.environ.get("ARTIF_DIR", "artifacts")
WHISPER_MODEL_SIZE = os.environ.get("WHISPER_MODEL", "small")  # tiny/base/small/medium/large-v3
DEVICE = os.environ.get("DEVICE", "auto")                      # auto/cpu/cuda
COMPUTE_TYPE = os.environ.get("COMPUTE_TYPE", "int8")          # int8/float16/int8_float16...

# ---------------------------
# Инициализация моделей
# ---------------------------
print("Загрузка Whisper…")
whisper = WhisperModel(WHISPER_MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)

print(f"Загрузка классификатора из {ARTIF_DIR}…")
clf_path = os.path.join(ARTIF_DIR, "clf.joblib")
labels_path = os.path.join(ARTIF_DIR, "labels.json")

if not os.path.exists(clf_path):
    raise FileNotFoundError(f"Не найден классификатор: {clf_path}. Запустите обучение и сохраните артефакты.")

if not os.path.exists(labels_path):
    raise FileNotFoundError(f"Не найден labels.json: {labels_path}. Запустите обучение и сохраните артефакты.")

clf = joblib.load(clf_path)
with open(labels_path, "r", encoding="utf-8") as f:
    ID2LABEL: Dict[int, str] = json.load(f)

# Попробуем достать «внутренний» эстиматор (если clf — Pipeline)
def _inner_estimator(model):
    return getattr(model, "named_steps", {}).get("clf", model)


# ---------------------------
# FastAPI приложение
# ---------------------------
app = FastAPI(title="ASR + Text Classifier API", version="1.0.0")


class InferResponse(BaseModel):
    label: int
    label_name: str
    text: str
    proba: Optional[Dict[str, float]] = None


class ClassifyRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/infer", response_model=InferResponse)
async def infer(audio: UploadFile = File(...)):
    """
    Принять аудио, распознать речь (Whisper), классифицировать текст.
    """
    # 1) Сохраняем во временный файл
    raw = await audio.read()
    ext = os.path.splitext(audio.filename or "audio")[1] or ".ogg"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name

    # 2) ASR
    try:
        segments_iter, info = whisper.transcribe(
            tmp_path,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            language=None  # автоопределение языка
        )
        text = " ".join(seg.text.strip() for seg in segments_iter).strip()
    finally:
        # удалим временный файл
        try:
            os.remove(tmp_path)
        except Exception:
            pass

    # 3) Классификация
    return _classify_text_response(text)


@app.post("/classify", response_model=InferResponse)
async def classify_text(req: ClassifyRequest):
    """
    Принять текст и классифицировать (для варианта, где бот делает ASR сам).
    """
    text = (req.text or "").strip()
    return _classify_text_response(text)


# ---------------------------
# Вспомогательная логика
# ---------------------------
def _classify_text_response(text: str) -> JSONResponse:
    # На случай пустого текста — всё равно прогоняем через модель,
    # чтобы поведение было стабильным (или можно вернуть специальную метку).
    try:
        label_id = int(clf.predict([text])[0])
    except Exception:
        # Если предсказание упало, безопасный фолбэк
        label_id = 0

    label_name = ID2LABEL.get(label_id, str(label_id))

    proba = None
    est = _inner_estimator(clf)
    if hasattr(est, "predict_proba"):
        try:
            probs = est.predict_proba([text])[0]
            # предполагаем, что классы упорядочены как при обучении (LabelEncoder)
            proba = {ID2LABEL[int(i)]: float(p) for i, p in enumerate(probs)}
        except Exception:
            proba = None

    return JSONResponse({
        "label": label_id,
        "label_name": label_name,
        "text": text,
        "proba": proba
    })

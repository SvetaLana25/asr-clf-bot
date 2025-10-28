# docker/server.Dockerfile
FROM python:3.11-slim

# Устанавливаем системные зависимости и FFmpeg (нужен для ASR)
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && \
    apt-get clean && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Скопируем зависимости и установим
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt scikit-learn joblib

# Копируем код сервера и артефакты модели
COPY server.py .

# Настройка окружения
ENV ARTIF_DIR=/app/artifacts
ENV WHISPER_MODEL=small
ENV DEVICE=auto
ENV COMPUTE_TYPE=int8

EXPOSE 8000

# Запускаем FastAPI-сервер
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

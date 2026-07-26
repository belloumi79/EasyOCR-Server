FROM python:3.10-slim

WORKDIR /app

# System deps for OpenCV + EasyOCR
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev \
      libgomp1 libffi-dev libjpeg-dev zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY server.py .

EXPOSE 5000

# Pre-download EasyOCR models during build (faster cold starts)
RUN python -c "import easyocr; easyocr.Reader(['ar', 'en'], gpu=False)" || true

CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "1", "--timeout", "120", "server:app"]

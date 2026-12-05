# Pin by tag; for a bit-for-bit pin also append @sha256:<digest> after `docker pull` (see README).
FROM python:3.11.9-slim
ENV PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock
COPY . .
ENV PYTHONPATH=/app/src
CMD ["make", "run"]

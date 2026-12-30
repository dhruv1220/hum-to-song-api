# hum-to-song API image. The reference catalog is NOT baked in (it
# derives from Lakh clean_midi and is not committed to this repo):
# mount it at /app/data/catalog.npz, or the server runs seed-DB only
# and says so in its banner.
#
#   docker build -t hum-to-song-api .
#   docker run -p 8000:8000 \
#     -e HUMTO_API_KEYS=<key> -e HUMTO_DAILY_QUOTA=100 \
#     -e HUMTO_USAGE_LOG=/app/data/usage.jsonl \
#     -v "$PWD/data:/app/data" hum-to-song-api
FROM python:3.12-slim

# ffmpeg decodes m4a/mp3/ogg/webm phone hums (WAV is native).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 HUMTO_WORKERS=4
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY humto/ humto/
COPY serve.py identify.py openapi.yaml ./

RUN useradd --system --home /app humto && mkdir -p /app/data \
 && chown -R humto /app
USER humto

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4)"

CMD ["python3", "serve.py", "--host", "0.0.0.0", "--port", "8000", \
     "--catalog", "data/catalog.npz"]

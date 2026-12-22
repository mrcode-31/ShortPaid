FROM node:24-slim AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npx next build

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends libpango-1.0-0 libpangoft2-1.0-0 libgl1 libglib2.0-0 fonts-noto-core && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY shortpaid/ shortpaid/
COPY data/ data/
COPY results/ results/
COPY models/minilm/ models/minilm/
COPY models/line_classifier/ models/line_classifier/
COPY models/layout_tagger/ models/layout_tagger/
COPY --from=web /web/out web/out
RUN useradd -m app && chown app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/health')"
CMD ["uvicorn", "shortpaid.api:app", "--host", "0.0.0.0", "--port", "8000"]

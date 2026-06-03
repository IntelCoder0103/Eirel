FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir "eirel>=0.5.0"

COPY app.py .
COPY submission.yaml .

EXPOSE 8080

HEALTHCHECK --interval=10s --timeout=5s --retries=6 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/healthz')" || exit 1

CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080"]
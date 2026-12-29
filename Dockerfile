FROM python:3.12-slim
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-serve.txt
COPY src/ src/
RUN useradd -m app
USER app
EXPOSE 8000
HEALTHCHECK --start-period=60s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://localhost:8000/health')"]
# Without POLICY_DIR the service runs an untrained stand-in, and /health says so.
CMD ["uvicorn", "src.serve:app", "--host", "0.0.0.0", "--port", "8000"]

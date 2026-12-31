FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_DISABLE_PIP_VERSION_CHECK=1 OMP_NUM_THREADS=4 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics CHIPINSPECT_ARTIFACTS=/app/artifacts
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock requirements.lock
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.lock
COPY requirements-cpu.txt requirements-cpu.txt
RUN pip install --no-cache-dir -r requirements-cpu.txt
COPY app app
COPY core core
COPY ui ui
COPY scripts scripts
COPY .streamlit .streamlit
RUN useradd --create-home inspector && mkdir -p /app/artifacts && chown -R inspector:inspector /app
USER inspector
EXPOSE 8017 8517
HEALTHCHECK --interval=20s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8017/health')"
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8017"]

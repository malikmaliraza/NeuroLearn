# Online version (Vercel container). On a laptop, use the venv instead - see README.
FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 TZ=Asia/Karachi OMP_NUM_THREADS=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
RUN apt-get update && apt-get install -y --no-install-recommends tzdata && rm -rf /var/lib/apt/lists/*
WORKDIR /srv
# CPU-only PyTorch: the normal package brings gigabytes of GPU libraries
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements-online.txt .
RUN pip install -r requirements-online.txt
COPY .streamlit .streamlit
COPY app app
COPY src src
COPY models models
COPY reports reports
COPY data/demo_seed.db data/demo_seed.db
RUN python -m compileall -q app src
EXPOSE 80
# Vercel accepts request bodies up to 4.5 MB, so uploads stop at 4 MB
CMD ["python", "app/serve.py", "--server.headless=true", "--server.fileWatcherType=none", "--server.maxUploadSize=4"]

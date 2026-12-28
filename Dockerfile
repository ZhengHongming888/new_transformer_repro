FROM python:3.12-slim
ARG http_proxy
ARG https_proxy
ARG no_proxy
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && \
    pip install "numpy==1.26.4" "pytest==8.3.4" "matplotlib==3.9.2" "transformers==4.57.6"
WORKDIR /work
CMD ["sleep", "infinity"]

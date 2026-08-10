ARG PYTHON_IMAGE=docker.m.daocloud.io/library/python:3.10-slim
FROM ${PYTHON_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install \
    --index-url https://mirrors.aliyun.com/pypi/simple \
    --trusted-host mirrors.aliyun.com \
    numpy==1.26.4 \
    pandas==2.2.3 \
    scipy==1.14.1 \
    scikit-learn==1.5.2 \
    matplotlib==3.9.3 \
    seaborn==0.13.2 \
    tqdm==4.67.1 \
    openai==1.57.4 \
    tiktoken==0.8.0 \
    PyMuPDF==1.24.13 \
    openpyxl==3.1.5 \
    anthropic==0.40.0 \
    Pillow==11.0.0 \
    pyautogen==0.2.35

WORKDIR /workspace

CMD ["python"]

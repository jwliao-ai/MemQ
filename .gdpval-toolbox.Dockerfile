FROM cr.metax-tech.com/public-init/maca/sglang:v0.5.7-qwen3.5-rc2-maca.ai.3.0.1032.20260227-torch2.8-py310-ubuntu22.04-amd64

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        libreoffice-calc \
        libreoffice-impress \
        libreoffice-writer \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
        openpyxl \
        python-docx \
        python-pptx \
        pypdf \
        Pillow \
        pandas \
        matplotlib \
        reportlab

WORKDIR /workspace

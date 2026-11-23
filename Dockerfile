# Hugging Face Spaces (Docker SDK). Free CPU Basic: 2 vCPU, 16 GB RAM.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/home/user/.cache/huggingface
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

USER user
# Bake the two models into the image so the Space starts without downloading them
RUN python -c "from sentence_transformers import SentenceTransformer as S; \
S('sentence-transformers/all-MiniLM-L6-v2', device='cpu'); S('sentence-transformers/clip-ViT-B-32', device='cpu')"

COPY --chown=user . .
RUN test -f app/models/ranker.joblib || python -m scripts.train_ranker --synthetic
EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]

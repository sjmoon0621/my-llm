FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential cmake \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir numpy huggingface_hub \
 && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir llama-cpp-python==0.3.38 \
      --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PYTHONUNBUFFERED=1
WORKDIR /home/user/app
COPY --chown=user . .

CMD ["bash", "start.sh"]

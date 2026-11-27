# Pocket TTS with the EPUB reader's voice-server API (API.md), on the CPU (Pocket is made for it: about 100M
# parameters, faster than real time on two cores).
FROM python:3.12-slim
# ffmpeg decodes reference clips in any format; curl is for the health check.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
# PyTorch's CPU build, from its own index (README, "On an NVIDIA GPU" for the CUDA one).
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --extra-index-url "$TORCH_INDEX" -r requirements.txt
COPY app.py .
# The weights (about 230 MB per language, fetched from the Hugging Face Hub when a language is first used) are
# kept in /models, a volume. The voices folder is mounted read-only at /data/voices.
ENV HF_HOME=/models VOICES_DIR=/data/voices PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "app.py"]

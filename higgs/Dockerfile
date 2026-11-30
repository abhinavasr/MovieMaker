# Higgs TTS 3 for Story Studio (see server.py). Same base as the 2026-11-30 bake-off image.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
RUN pip install --no-cache-dir "transformers==5.5.0" accelerate safetensors tokenizers soundfile \
    "torchaudio==2.8.0" numpy tqdm librosa fastapi "uvicorn[standard]" python-multipart
WORKDIR /app
COPY vendor/native.py /app/native.py
COPY vendor/assets /app/assets
COPY server.py /app/server.py
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8099"]

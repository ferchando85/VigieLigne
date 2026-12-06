# Image sans GPU : tests, évaluation, ablations, graphiques, médias et inférence sur processeur.
# TensorRT demande un GPU NVIDIA, et l'entraînement est long sans GPU : voir docs/reproduire.md et le notebook Kaggle.
#
#   docker build -t vigieligne .
#   docker run --rm vigieligne                                  # refait les mesures à partir des détections brutes
#   docker run --rm -v "$PWD/conveyorad_data:/app/conveyorad_data" vigieligne --depuis telecharger   # la chaîne publiée, sur CPU
FROM python:3.12-slim-bookworm

# libgl1 et libglib2.0-0 : exigés par opencv-python
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# Roues PyTorch « cpu » : même version que requirements.txt, sans les bibliothèques CUDA (image nettement plus petite)
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .
# L'image n'est construite que si les tests passent
RUN python -m pytest -q tests -p no:cacheprovider

ENTRYPOINT ["python", "reproduire.py"]
CMD ["--depuis", "evaluer", "--jusqua", "evaluer"]

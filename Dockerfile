# Image Python officielle
FROM python:3.11-slim

# Dossier de travail dans le conteneur
WORKDIR /app

# Configuration Python
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Dépendances système
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Installation des dépendances Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copie du code de l'API
COPY api/ ./api/

# Copie du modèle champion
COPY models/champion/ ./models/champion/

# Port de FastAPI
EXPOSE 8000

# Démarrage de l'API
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]


FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Create a non-root application user
RUN groupadd --system --gid 10001 smartshop && \
    useradd --system --uid 10001 --gid smartshop \
    --create-home smartshop && \
    mkdir -p /mlflow/artifacts && \
    chown -R smartshop:smartshop /mlflow

# Install locked dependencies from binary wheels only
COPY requirements.lock.txt .

RUN pip install --no-cache-dir \
    --only-binary=:all: \
    --require-hashes \
    -r requirements.lock.txt

# Copy existing application and champion model
COPY --chown=smartshop:smartshop api/ ./api/
COPY --chown=smartshop:smartshop models/champion/ ./models/champion/

# Run application without root privileges
USER smartshop

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]

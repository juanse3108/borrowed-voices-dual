# Docker image for hosting the Borrowed Voices server, e.g. as a Hugging Face "Docker" Space.
# Put your exported model at models/rave.ts (or set RAVE_MODEL).
FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY app.py .
COPY models ./models
ENV RAVE_MODEL=/app/models/rave.ts \
    ALLOWED_ORIGINS=* \
    MAX_SECONDS=8
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]

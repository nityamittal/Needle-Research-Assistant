FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080

# Run as an unprivileged user: if PDF parsing or any dependency is ever
# compromised, the attacker does not get root inside the container.
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

# All current dependencies ship prebuilt wheels, so no build-essential needed
# (smaller image, smaller attack surface).
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# .dockerignore keeps .env, .git, PDFs/ etc. out of the image.
COPY --chown=appuser:appuser . .

USER appuser

EXPOSE 8080

CMD ["streamlit", "run", "app.py", "--server.port=8080", "--server.address=0.0.0.0"]

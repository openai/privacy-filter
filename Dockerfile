FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1
ENV IN_DOCKER=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY opf ./opf
COPY OUTPUT_SCHEMAS.md SECURITY.md LICENSE ./

RUN pip install --upgrade pip \
    && pip install .

RUN mkdir -p /var/lib/opf/uploads /models/privacy_filter

EXPOSE 8080

CMD ["gunicorn", "-w", "1", "-b", "0.0.0.0:8080", "opf._server.wsgi:app"]

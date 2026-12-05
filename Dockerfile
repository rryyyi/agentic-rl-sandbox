FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir . \
    && useradd --create-home sandbox \
    && mkdir /results \
    && chown sandbox:sandbox /results
USER sandbox
ENTRYPOINT ["agentic-rl-sandbox"]
CMD ["benchmark", "--output", "/results"]

FROM python:3.12-slim AS base

# Install system deps for git, grep, and neo4j bolt driver
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl gcc && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Dependencies ───────────────────────────────────────────────────────────────
FROM base AS deps
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]"

# ── Final image ────────────────────────────────────────────────────────────────
FROM deps AS runtime
COPY . .

# Configure git for agent commits
RUN git config --global user.email "codeforge@ai" && \
    git config --global user.name "CodeForgeV2"

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/v1/health || exit 1

CMD ["python", "-m", "codeforgeV2", "serve", "--host", "0.0.0.0", "--port", "8000"]

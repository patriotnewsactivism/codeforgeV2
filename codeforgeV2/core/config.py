"""
CodeForgeV2 — Configuration
Typed settings loaded from environment variables. Single source of truth.
"""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── LLM Providers ──────────────────────────────────────────────────────────
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")

    # ── Primary model IDs ──────────────────────────────────────────────────────
    model_strong: str = Field(default="claude-opus-4-8", alias="MODEL_STRONG")
    model_balanced: str = Field(default="claude-sonnet-4-6", alias="MODEL_BALANCED")
    model_fast: str = Field(default="claude-haiku-4-5-20251001", alias="MODEL_FAST")

    # ── Memory Backends ────────────────────────────────────────────────────────
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")
    qdrant_url: str = Field(default="http://localhost:6333", alias="QDRANT_URL")
    neo4j_uri: str = Field(default="bolt://localhost:7687", alias="NEO4J_URI")
    neo4j_user: str = Field(default="neo4j", alias="NEO4J_USER")
    neo4j_password: str = Field(default="", alias="NEO4J_PASSWORD")

    # ── GitHub / GitOps ───────────────────────────────────────────────────────
    github_token: str = Field(default="", alias="GITHUB_TOKEN")
    github_repo: str = Field(default="patriotnewsactivism/codeforgeV2", alias="GITHUB_REPO")
    argocd_url: str = Field(default="", alias="ARGOCD_URL")
    argocd_token: str = Field(default="", alias="ARGOCD_TOKEN")

    # ── API Server ─────────────────────────────────────────────────────────────
    api_host: str = Field(default="0.0.0.0", alias="API_HOST")
    api_port: int = Field(default=8000, alias="API_PORT")
    api_cors_origins: list[str] = Field(
        default=["http://localhost:3000", "http://localhost:5173"],
        alias="API_CORS_ORIGINS",
    )

    # ── Cost Budget ────────────────────────────────────────────────────────────
    max_tokens_per_task: int = Field(default=500_000, alias="MAX_TOKENS_PER_TASK")
    max_cost_per_task_usd: float = Field(default=5.0, alias="MAX_COST_PER_TASK_USD")

    # ── Feature Flags ──────────────────────────────────────────────────────────
    enable_gitops: bool = Field(default=False, alias="ENABLE_GITOPS")
    enable_episodic_memory: bool = Field(default=False, alias="ENABLE_EPISODIC_MEMORY")
    enable_graphrag: bool = Field(default=False, alias="ENABLE_GRAPHRAG")
    debug: bool = Field(default=False, alias="DEBUG")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()

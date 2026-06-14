# CodeForgeV2 🔥

> Autonomous, self-improving, multi-agent software engineering platform.

## Architecture

```
Layer 1: Spawn Engine (Agent Factory + Topology Registry + Orchestrator)
Layer 2: Memory (Redis Streams + GraphRAG/Neo4j + Qdrant Episodic)
Layer 3: GitOps Bridge (Branch → PR → CI → Human Gate → Canary Deploy)
Layer 4: Learning Loop (Forensic → Mutation Engine → Reflection Agent)
Layer 5: Debate Engine (Proponent / Opponent / Moderator consensus)
Layer 6: Tool Governance (MCP Manifest + Sentry Agent)
```

## Agent Roles

| Role | Model Tier | Purpose |
|------|-----------|---------|
| Architect | Strong | Decomposes PRD into epics |
| Implementer | Balanced | Writes code to pass tests |
| Tester | Balanced | TDD — tests before code |
| Reviewer | Strong | Security, contracts, coverage |
| DevOps | Balanced | Infra, deploy, canary |
| Sentry | Fast | Real-time tool call monitoring |
| Forensic | Strong | Root cause analysis |
| Reflection | Strong | Nightly prompt mutation |
| Strategist | Strong | Weekly topology evaluation |

## Workflows

- **A: Greenfield** — PRD → Architect → TDD pairs → Review → Deploy
- **B: Bug Repair** — Anomaly → Forensic → Fixer → Regression test → Deploy
- **C: Refactoring** — Archaeologist → Debate → Refactor → Test → Deploy

## Debate Consensus

All architectural decisions flow through a structured JSON debate:
- **Proponent** argues FOR the change
- **Opponent** finds flaws and edge cases  
- **Moderator** scores evidence and decides: `PROCEED | REFINE | ESCALATE`

## Safety

- Every destructive operation requires 3-Agent Debate + human gate
- DevOps `deploy()` requires a signed `DeploymentCertificate` from Reviewer
- All code runs in ephemeral Firecracker containers
- Sentry monitors tool calls in real-time against MCP manifest
- No agent can approve its own output

## Quick Start

```bash
pip install -e ".[dev]"

# Configure environment
cp .env.example .env
# Set: OPENAI_API_KEY, REDIS_URL, NEO4J_URI, QDRANT_URL, GITHUB_TOKEN

# Run tests
pytest tests/

# Start orchestrator
python -m codeforgeV2.main
```

## Environment Variables

```
OPENAI_API_KEY=
REDIS_URL=redis://localhost:6379
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=
QDRANT_URL=http://localhost:6333
GITHUB_TOKEN=
GITHUB_REPO=patriotnewsactivism/codeforgeV2
ARGOCD_URL=
ARGOCD_TOKEN=
```

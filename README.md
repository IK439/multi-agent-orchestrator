# Multi-Agent Orchestrator

A framework-independent, asynchronous Python engine for coordinating specialised AI agents through validated execution plans, bounded concurrency, failure recovery, and execution-wide resource budgets.

Built as Project 7 of my AI Engineering Portfolio Programme. The orchestration core is implemented in Python without an agent orchestration framework; FastAPI provides a separate HTTP interface.

## Highlights

- Intelligent routing across direct, sequential, parallel and evaluator-optimiser strategies.
- Six specialised agent roles: router, planner, researcher, analyst, writer and critic.
- Validated directed acyclic task graphs with dependency-aware asynchronous scheduling.
- Explicit dependency-output sharing, bounded context and immutable request/result models.
- Bounded retries with exponential backoff and jitter, task and execution deadlines, partial results, and dependency failure propagation.
- Provider-independent OpenAI and Anthropic adapters with managed asynchronous client lifecycles.
- Execution-isolated provider-attempt and reported-token budgets, including routing, planning, retries and evaluation.
- Authenticated REST endpoint with request-body limits, admission control and sanitised errors.
- 716 passing automated tests, 100% statement and branch coverage, and successful live validation with both providers.

## Architecture

```mermaid
flowchart TD
    Client["HTTP client"] --> API["FastAPI boundary: auth, body limits, capacity"]
    API --> Engine["Orchestration engine"]
    Python["Python caller"] --> Engine
    Engine --> Router["Router agent"]
    Router --> Strategy{"Selected strategy"}
    Strategy -->|Direct| Graph["Validated execution plan / dependency graph"]
    Strategy -->|Sequential, parallel, evaluator-optimiser| Planner["Planner agent"]
    Planner --> Graph
    Graph --> Scheduler["Dependency-aware scheduler"]
    Scheduler --> Executor["Task executor: deadline and retries"]
    Executor --> Specialists["Researcher / analyst / writer"]
    Specialists --> Output["Dependency outputs and task results"]
    Output --> Review{"Evaluator-optimiser?"}
    Review -->|Yes| Critic["Critic: structured evaluation"]
    Critic -->|Revision required and allowed| Writer["Writer: revise output"]
    Writer --> Critic
    Critic -->|Approved or limit reached| Result["Execution result"]
    Review -->|No| Result
    Engine -.-> Budget["Execution-scoped budget"]
    Router -.-> Budget
    Planner -.-> Budget
    Executor -.-> Budget
    Critic -.-> Budget
    Writer -.-> Budget
    Router --> Registry["Provider abstraction"]
    Planner --> Registry
    Specialists --> Registry
    Critic --> Registry
    Writer --> Registry
    Registry --> OpenAI["OpenAI"]
    Registry --> Anthropic["Anthropic"]
```

The engine owns orchestration. Router and planner outputs are treated as data and validated before specialist execution. All agent calls, including routing, planning, evaluation and revision, pass through the task executor; the diagram abbreviates these shared paths for readability.

### Execution strategies

| Strategy | Behaviour |
| --- | --- |
| Direct | Select one suitable specialist without a planning call. |
| Sequential | Execute an ordered chain of dependent tasks. |
| Parallel | Execute independent tasks concurrently within capacity limits, then consolidate their results. |
| Evaluator-optimiser | Evaluate generated output and perform a bounded number of revisions. |

For example, a researcher and analyst can work on independent evidence while a writer waits for both results. The scheduler admits ready tasks as execution slots become available, rather than waiting for an entire batch to finish.

## Engineering decisions

| Concern | Approach |
| --- | --- |
| Agent specialisation | Shared execution behaviour with role-specific instructions and an explicit agent registry. |
| Plan correctness | Validate structured output, allowed roles, unique IDs, dependency references, cycles, strategy topology and a single terminal task for planned workflows. |
| Concurrency | Dependency-aware scheduling with Python's `asyncio.TaskGroup` and bounded task admission. |
| Failure handling | Retry transient provider errors only; preserve completed work where possible and block tasks whose prerequisites fail. |
| Cost control | Reserve an attempt before dispatch; include provider-reported token usage from successful and failed attempts. Disable SDK-level retries. |
| State isolation | Immutable data models and a separate budget for each execution, propagated through the asynchronous context. |
| Provider portability | Normalise provider responses and errors. Remove only a recognised enclosing JSON code fence before strict schema validation. |
| Security | Separate trusted role instructions from untrusted task data, constrain allowed roles and graph structure, bound context and inbound requests, and sanitise API errors. |

## Technology stack

- Python 3.12+
- FastAPI and Uvicorn
- Pydantic and Pydantic Settings
- OpenAI and Anthropic asynchronous SDKs
- Pytest, pytest-asyncio and pytest-cov
- Ruff, strict Mypy and pip-audit

## Getting started

Requires Python 3.12 or newer. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

The automated tests and simulated benchmark do not require AI provider credentials.

### Configuration

Supply configuration through environment variables. Do not commit API keys, bearer tokens, or local credential files. The application does not require a `.env` file.

| Environment variable | Purpose / example |
| --- | --- |
| `ORCHESTRATOR_OPENAI_API_KEY` | OpenAI API credential, when using OpenAI |
| `ORCHESTRATOR_ANTHROPIC_API_KEY` | Anthropic API credential, when using Anthropic |
| `ORCHESTRATOR_API_API_KEY` | Required local HTTP bearer credential (32–128 URL-safe ASCII characters) |
| `ORCHESTRATOR_API_PROVIDER` | Required provider: `openai` or `anthropic` |
| `ORCHESTRATOR_API_MODEL` | Required model ID for the selected provider |

Key operational defaults:

| Environment variable | Default |
| --- | ---: |
| `ORCHESTRATOR_MAX_TASKS` | 20 |
| `ORCHESTRATOR_MAX_CONCURRENCY` | 4 |
| `ORCHESTRATOR_MAX_REVISIONS` | 2 |
| `ORCHESTRATOR_MAX_RETRIES` | 2 |
| `ORCHESTRATOR_MAX_PROVIDER_CALLS` | 30 |
| `ORCHESTRATOR_MAX_TOTAL_TOKENS` | 50,000 |
| `ORCHESTRATOR_TASK_TIMEOUT_SECONDS` | 30 |
| `ORCHESTRATOR_EXECUTION_TIMEOUT_SECONDS` | 120 |
| `ORCHESTRATOR_API_MAX_REQUEST_BYTES` | 256,000 |
| `ORCHESTRATOR_API_MAX_CONCURRENT_EXECUTIONS` | 2 |

Settings are validated against explicit ranges. Token limits are based on reported usage, not a hard monetary spending cap.

### Run the REST API

Use a local development shell. Generate a random local bearer token using Python's `secrets.token_urlsafe(32)` and securely keep it for the client configuration. This token is separate from the provider credential.

The following example uses OpenAI. Enter credentials only in your own terminal when prompted; input is hidden.

```bash
printf 'OpenAI API key: '
read -rs ORCHESTRATOR_OPENAI_API_KEY
printf '\n'
export ORCHESTRATOR_OPENAI_API_KEY

printf 'Local API bearer token: '
read -rs ORCHESTRATOR_API_API_KEY
printf '\n'
export ORCHESTRATOR_API_API_KEY

export ORCHESTRATOR_API_PROVIDER=openai
export ORCHESTRATOR_API_MODEL=gpt-4.1-mini

python -m uvicorn orchestrator.api.app:create_app --factory --host 127.0.0.1 --port 8000
```

For Anthropic, supply the Anthropic credential, select `anthropic`, and use an available Anthropic model ID.

In a second terminal, activate the virtual environment and supply the same local bearer token. The client below reads it from the environment rather than embedding the secret in code or command-line arguments.

```bash
source .venv/bin/activate
printf 'Local API bearer token: '
read -rs ORCHESTRATOR_API_API_KEY
printf '\n'
export ORCHESTRATOR_API_API_KEY

python - <<'PY'
import os
import httpx

response = httpx.post(
    "http://127.0.0.1:8000/v1/orchestrate",
    headers={
        "Authorization": "Bearer " + os.environ["ORCHESTRATOR_API_API_KEY"],
    },
    json={
        "objective": "Extract and compare the supplied dispatch identifiers.",
        "evidence": [
            "North warehouse identifier: ALPHA-17.",
            "South warehouse identifier: BRAVO-23.",
        ],
    },
    timeout=150.0,
)
response.raise_for_status()
print(response.json())
PY
```

These examples make real provider requests. The routing strategy and output may vary.

### HTTP endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/health` | Application readiness without a provider request. |
| POST | `/v1/orchestrate` | Authenticated orchestration using an objective and optional evidence. |

The response includes an execution identifier, execution status, final output, task results, reported token usage, admitted provider attempts, budget indicators and duration. Successful HTTP transport does not imply successful orchestration: inspect the returned execution status.

The API rejects unauthenticated requests (401), invalid request data (422), unsupported content types or encodings (415), oversized bodies (413), request-body timeouts (408), and excess concurrent executions (429). Public documentation endpoints are disabled.

## Testing and verification

```bash
ruff format --check src tests scripts
ruff check src tests scripts
mypy src scripts
pytest --cov=orchestrator --cov-branch --cov-report=term-missing --cov-fail-under=100 -W error
python -m pip check
pip-audit
```

Measured final results on macOS, Python 3.12.10:

| Measure | Result |
| --- | ---: |
| Automated tests | 716 passed |
| Statement coverage | 100% (994 statements) |
| Branch coverage | 100% (204 branches) |
| Test suite duration | 5.64 seconds |
| Ruff formatting and linting | Passed |
| Strict Mypy | Passed |
| Dependency consistency | No broken requirements found |
| Dependency vulnerability audit | No known vulnerabilities found at audit time |
| Pytest warnings | 0 |

Tests cover data contracts, agent and provider adapters, task graphs, concurrency, context bounds, failure recovery, retries, budget isolation, JSON normalisation, API authentication, request limits and application lifecycle. Provider calls are simulated in automated tests. Coverage applies to the orchestration package, not the standalone validation scripts.

## Performance benchmark

```bash
python scripts/benchmark.py
```

A deterministic workload executes the same three-task dependency graph with a simulated 20 ms latency per provider call. The only changed variable is task concurrency. Each configuration uses 20 measured executions and two excluded warm-up executions. All 44 executions passed correctness and usage checks.

| Configuration | Median latency |
| --- | ---: |
| Serial scheduling (concurrency 1) | 106.17 ms |
| Parallel scheduling (concurrency 2) | 85.86 ms |
| Speedup | 1.24x |
| Median latency reduction | 19.1% |

**These are simulated results**, not production latency or throughput claims. Routing, planning and final consolidation remain sequential in the workload, so the end-to-end speedup is lower than the maximum parallelism.

## Live provider validation

The live validation script uses synthetic evidence, checks the selected parallel strategy, requires the expected three specialist roles and verifies that both reference identifiers survive into the final output.

After setting the appropriate provider credential:

```bash
python scripts/validate_live.py --provider openai --model gpt-4.1-mini
python scripts/validate_live.py --provider anthropic --model claude-haiku-4-5
```

Both runs are limited to five admitted provider attempts, with retries disabled and a reported-token threshold of 12,000.

| Metric | OpenAI | Anthropic |
| --- | ---: | ---: |
| Model | gpt-4.1-mini | claude-haiku-4-5 |
| Strategy | Parallel | Parallel |
| Completed specialists | 3 | 3 |
| Provider attempts | 5 | 5 |
| Input tokens | 1,751 | 2,508 |
| Output tokens | 359 | 1,282 |
| Total reported tokens | 2,110 | 3,790 |
| Duration | 7.04 s | 11.97 s |
| Evidence validation | Passed | Passed |

The successful OpenAI run followed improvements to the routing and planning instructions. The Anthropic run followed the addition of narrow JSON-fence normalisation; subsequent regression tests verified that ordinary raw JSON remains unchanged and invalid schemas are rejected.

These individual live executions establish integration and evidence-preservation for the tested scenario. They do not establish general model accuracy, compare provider performance statistically, or independently measure overlap between live network calls.

## Security, privacy and limitations

- Provider credentials and HTTP bearer credentials are loaded from the environment. OpenAI requests disable response storage where supported; provider-side processing and retention remain subject to provider settings and policies.
- Prompt boundaries, context limits and plan validation reduce risk but do not guarantee immunity to prompt injection or inaccurate model outputs.
- Specialist agents operate on supplied evidence and dependency outputs; the researcher is not a web-browsing or external-tool agent.
- The provider-call limit counts admitted agent attempts, including retries. A failed attempt may not reach the remote provider; unreported token usage remains unknown.
- Reported token totals may exceed the configured threshold when calls are already in flight or a single response crosses the limit.
- Retry delays, timeouts and cancellation limit local work. They cannot guarantee immediate cancellation of remote provider processing or charges.
- Completed results collected before a timeout are preserved where possible; uncollected in-flight work may be absent, and a timed-out revision may leave the previously established final output.
- Concurrency limits and execution budgets are process-local and execution-local respectively, not distributed quotas.
- The API is intended for protected local development. Public deployment requires appropriate transport security, access controls, request rate limiting, deployment-level resource limits and operational monitoring.

## Project structure

```text
multi-agent-orchestrator/
├── src/orchestrator/
│   ├── agents/           # Agent contracts, roles, prompts and registration
│   ├── providers/        # Provider contracts, adapters and client lifecycle
│   ├── api/              # HTTP configuration, security and application
│   ├── models.py         # Agent roles and task definitions
│   ├── requests.py       # Orchestration input
│   ├── results.py        # Task results and token usage
│   ├── execution.py      # Execution outcome
│   ├── routing.py        # Routing decision contracts
│   ├── plans.py          # Execution plan contracts
│   ├── planning.py       # Routing and validated plan construction
│   ├── graph.py          # Dependency graph validation
│   ├── scheduler.py      # Dependency-aware scheduling
│   ├── executor.py       # Task execution, retries and deadline
│   ├── evaluation.py     # Critic evaluation contract
│   ├── revision.py       # Bounded evaluator-optimiser workflow
│   ├── budget.py         # Resource limits
│   ├── tracking.py       # Execution-scoped accounting context
│   ├── structured.py     # Structured output normalisation
│   └── engine.py         # Orchestration lifecycle
├── scripts/
│   ├── benchmark.py
│   └── validate_live.py
├── tests/
└── pyproject.toml
```

This project demonstrates how to combine probabilistic AI decisions with deterministic software constraints, rather than delegating control over scheduling, resource budgets and failure handling to language models.

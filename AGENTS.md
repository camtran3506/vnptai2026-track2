# AGENTS.md

Instructions and ground rules for working on this repository (**VNPT AI Hackathon 2026 — Track 2: The Builder**).

---

## 1. Project Overview

In Track 2, every team gets access to the same three VNPT AI models through an OpenAI-compatible gateway. **What is scored is the agent harness** — a Python `BaseAgent` subclass for **Harbor `0.27.0`** that orchestrates those models to complete CLI and GUI tasks inside Docker containers.

- **Task suite**:
  - `kit/tasks/examples/` — **6 example tasks** (one per domain `d1`–`d6`) with local verifiers (`tests/`) and reference solutions (`oracle`).
  - `kit/tasks/public/` — **100 public tasks** across 6 domains (`d1`–`d6`, 16–17 tasks each, ~23 GUI tasks) with no local verifiers; scored on submission.
- **Per-task time limit**: **600 seconds (10 minutes)**.
- **Grading**: Evaluates the **final container state** (e.g., files in `/app/output/`, database/web-app state changes), never the agent's self-reported message.

---

## 2. Repository Layout & Immutable Files

```text
.
├── docs/
│   └── LLM-API-Intergration.pdf   # Official LLM API integration guide (BTC)
├── kit/
│   ├── README.md                  # Official starter kit guide
│   ├── pyproject.toml             # Installs `track2` CLI and `harbor==0.27.0`
│   ├── track2.json                # Standard config (api_format, environment)
│   ├── CHECKSUMS.json             # Expected checksums for tasks
│   ├── RELEASE                    # Kit release version identifier
│   ├── IMAGES.txt                 # Base Docker image digests
│   ├── track2/                    # Official `track2` CLI (cli.py, pack.py, etc.)
│   └── tasks/
│       ├── examples/              # 6 graded example tasks
│       └── public/                # 100 public evaluation tasks
└── .env.example                   # Template for kit/.env.team
```

### Do NOT Modify
Never edit, add, or leave stray files in any of the following (doing so breaks checksum verification, yields **0 points**, or violates hackathon rules):
- `kit/track2.json`
- `kit/CHECKSUMS.json`
- `kit/RELEASE`
- `kit/IMAGES.txt`
- Anything inside `kit/tasks/` (`examples/` or `public/`)
- Any completed job directory under `kit/jobs/<batch_id>/` (results, artifacts, `trajectory.json`, etc.)

---

## 3. Harness Contract & Coding Rules

### Class Interface
Implement a subclass of `harbor.agents.base.BaseAgent` with `setup()` and `run()`, importable via `--agent-import-path <package>.<module>:<Class>` from the working directory where `track2` runs:

```python
from harbor.agents.base import AgentCapabilities, BaseAgent
from harbor.agents.terminus_2.terminus_2 import Terminus2

class YourAgent(BaseAgent):
    MODEL_CONNECTION = Terminus2.MODEL_CONNECTION
    capabilities = AgentCapabilities(base_url=True)
```

Without `MODEL_CONNECTION` and `AgentCapabilities(base_url=True)`, Harbor rejects the agent with `does not support inference connection overrides`.

### Mandatory Runtime Constraints
1. **Async only**: Use `openai.AsyncOpenAI` inside `run()`. Multiple tasks execute concurrently in the same process; synchronous API calls will block other tasks.
2. **Dynamic configuration (Round 2 compliance)**:
   - Gateway URL: `self.model_connection.resolved_base_url`
   - API key: `self.model_connection.api_key`
   - Allowed model names: `os.environ["VNPTAI_MODELS"].split(",")` (first entry is also in `self.model_connection.model_id`)
   - **Never hardcode** API keys, gateway URLs, or model IDs. In Round 2, organizers inject these at runtime.
3. **Container & network isolation**:
   - Interact with the task container **only** via `environment.exec(...)`, `environment.upload_file(...)`, and `environment.download_file(...)`.
   - Write logs **only** to `self.logs_dir`.
   - Do **not** read host files, invoke `docker`, or make network requests to anything other than the BTC gateway.
4. **Write `trajectory.json` every step**:
   - Save `trajectory.json` inside `self.logs_dir` after every step, recording the model's response content and response `id`.
   - Trials missing `agent/trajectory.json` are treated as invalid.
   - Keep logged data (screenshots, outputs) lean so packed batches stay under **200 MB**.
5. **No unauthorized dependencies or external models**:
   - Only use the three models provided by the BTC gateway. Calling any external model results in **disqualification**.

---

## 4. LLM API Rules & Best Practices

- **Endpoint**: `POST https://api.genai.vnpt.vn/llm/v1/chat/completions` (OpenAI Chat Completions compatible; pass `"stream": false` to receive the full response in one call, or use streaming with `stream_options={"include_usage": True}`).
- **Quota**: **150M tokens** shared across all three models per team key (HTTP `429` when exceeded).

### Models

| Model | `model` ID | Best For | Context | Reasoning Control |
|---|---|---|---|---|
| **V Flash** | `vnptai-hackathon-2026/v-flash` | Coding, simple tasks | 128K | `extra_body={"chat_template_kwargs": {"enable_thinking": True/False}}` |
| **V Swift** | `vnptai-hackathon-2026/v-swift` | General / majority of tasks | 64K | `extra_body={"chat_template_kwargs": {"enable_thinking": True/False}}` |
| **V Pro** | `vnptai-hackathon-2026/v-pro` | Complex tasks, long tool chains | 64K | `reasoning_effort`: `"low"`, `"medium"`, or `"xhigh"` (omit to disable) |

> **Important**: `v-pro` does **not** support `reasoning_effort` values `"minimal"`, `"high"`, or `"max"`. Reasoning is **off by default** on all three models. For direct HTTP requests, place `chat_template_kwargs` at the top level of the JSON body; with the `openai` Python SDK, put `top_k`, `repetition_penalty`, and `chat_template_kwargs` inside `extra_body`.

### Request Rules
- **System prompt**: Include exactly **one** `system` message placed at the start (otherwise models tend to open with greetings/self-introductions).
- **Reasoning token budget**: Set `max_tokens >= 8192` when reasoning is enabled (reasoning tokens count toward `max_tokens`). If `content` is empty and `finish_reason == "length"`, reasoning exhausted `max_tokens`.
- **Context compaction**: Context limits cover all messages, images, tool schemas, reasoning tokens, and output. Compact/truncate conversation history well before hitting 64K/128K.
- **Vision**: All 3 models accept base64 `image_url` (`data:image/png;base64,...` or `image/jpeg`) in `user` or `tool` messages **only** — never in `system`. Images cost ~1 token per 1,024 px; resize/crop before sending.
- **Tool calling**:
  - Use `tool_choice="required"` if a step must call a tool (especially with V Flash, which may otherwise emit commands as plain text).
  - Always validate `call.function.arguments` as JSON and check required parameter names before executing.
  - Preserve assistant messages containing `tool_calls` verbatim in history, with exactly **one** matching `tool` message per `tool_call_id`.

### Timeouts, Retries & Error Handling
- **Per-request timeout**: Always set `timeout` (e.g., `timeout=120`, `max_retries=2`). Remember SDK retries multiply worst-case latency (`timeout=120` + `max_retries=2` can take up to **6 minutes**, close to the 10-minute task cap).
- **Infrastructure errors (let propagate when unrecoverable)**: `track2` / Harbor automatically retries up to **2 times** (and `track2 batch resume` retries them) when the harness lets these exact exception classes propagate:
  - `ServiceUnavailableError`
  - `InternalServerError`
  - `APIConnectionError`
  - `RateLimitError`
- **Harness / request errors (handle inside harness)**:
  - Catch `openai.APIError` for non-transient failures (e.g., `400 bad_request` context overflow → compact history; bad JSON tool args → reprompt; model failure → fallback model).
  - **Note on HTTP 500**: The gateway can return `500` for invalid parameters or request format — inspect `error.message` before blindly retrying.
  - Unhandled harness crashes and task timeouts are **never retried** and score **0**.

---

## 5. Security & Secret Hygiene

- Store team credentials **only** in `kit/.env.team` (never commit it to git or share it):
  ```env
  VNPTAI_API_KEY=<team API key>
  VNPTAI_BASE_URL=https://api.genai.vnpt.vn/llm/v1
  VNPTAI_MODELS=vnptai-hackathon-2026/v-swift,vnptai-hackathon-2026/v-flash,vnptai-hackathon-2026/v-pro
  ```
- Never write the API key into source code, git history, Docker images, logs, or `trajectory.json`.
- `track2 submit pack` scans every file in the job directory and **refuses to package** if any used API key is found.
- When reporting gateway issues to BTC (`vnptai@vnpt.vn` / `088 956 1166`), include timestamp, model name, HTTP code, `error` payload, and response `id` — **never** the API key.

---

## 6. Standard Workflow & Submission Rules

Run commands from inside `kit/` with the virtual environment activated (Python >= 3.12, Docker running, >= 8 GB RAM, >= 30 GB free disk):

```bash
# 1. Verify Docker, Harbor 0.27.0, disk, base images, gateway, and models
track2 doctor

# 2. Verify grader on an example task (must score 1.0)
track2 run -p tasks/examples/<task_name> -a oracle

# 3. Test built-in agent or your custom harness on example tasks
track2 run -p tasks/examples/<task_name> -a terminus-2
track2 run -p tasks/examples/<task_name> --agent-import-path <pkg>.<module>:<Class>

# 4. Run an official batch over all 100 public tasks (unique batch ID, 1 trial per task)
track2 batch run --batch-id b0001 --agent-import-path <pkg>.<module>:<Class> -n 4

# 5. Resume an interrupted batch (never start a new batch to fill missing tasks)
track2 batch resume b0001

# 6. Package for submission -> batch_b0001.zip
track2 submit pack b0001
```

### Batch & Leaderboard Rules
- **One batch = one run per public task**: Never merge trials from different batches. Trials from another batch score **0**; any task with **>1 trial** causes the **entire batch to be rejected**.
- **Max package size**: **200 MB** (`batch_<id>.zip`).
- **Rate limit**: Max **5 submissions per day** (Vietnam time).
- **Scoring**: Each graded batch receives its own score; the leaderboard displays each team's **highest** score.
- **Batch IDs**: `[A-Za-z0-9][A-Za-z0-9_-]{0,39}`. If rejected during upload validation (bad format / oversized), the same batch ID can be resubmitted; once accepted past intake, that batch ID cannot be reused.
- **Supported flags only**: `track2` accepts only the flags documented in `track2 run --help`, `track2 batch run --help`, and `track2 batch resume --help`.

# LMMS-Eval Web UI

Web-based User Interface for LMMS-Eval built with React + Vite + Tailwind CSS and FastAPI.

## Architecture

- **Backend**: FastAPI (Python) - handles model/task discovery, evaluation runs
- **Frontend**: React + Vite + Tailwind CSS - modern web UI

## Requirements

- Python 3.10+
- Node.js 18+ (for building the frontend)

## Installation

The web UI will be automatically built on first run. Or build manually:

```bash
cd lmms_eval/tui/web
npm install
npm run build
```

## Usage

### Quick Start

```bash
uv run lmms-eval-ui
```

This starts the server on http://localhost:8000 and opens your browser with an access link (`http://localhost:8000/?token=...`). The link is also printed in the terminal; open it again if you close the browser.

### Manual Startup

```bash
# Start server only (prints a generated access token on startup)
uv run uvicorn lmms_eval.tui.server:app --host 127.0.0.1 --port 8000

# Then open http://localhost:8000/?token=<token> in your browser
```

### Custom Port

```bash
LMMS_SERVER_PORT=3000 LMMS_EVAL_TUI_ALLOWED_ORIGINS=http://localhost:3000 uv run lmms-eval-ui
```

## Security configuration

The TUI is a trusted-network tool. Its default browser origins are `http://localhost:8000`, `http://127.0.0.1:8000`, `http://localhost:5173`, and `http://127.0.0.1:5173`. An operator may replace them with a comma-separated exact-origin allowlist:

```bash
LMMS_EVAL_TUI_ALLOWED_ORIGINS=https://tui.internal.example uv run lmms-eval-ui
```

Every request must carry a per-server access token, so other users on the same machine cannot use your running UI. The token is generated randomly at startup, or read from `LMMS_EVAL_TUI_TOKEN` (at least 32 characters) if set. Opening `/?token=<token>` once stores it in an `HttpOnly`, `SameSite=Strict` cookie and removes it from the URL; scripts can send `Authorization: Bearer <token>` instead. Treat the access link like a password.

The server listens on `127.0.0.1` only. To use a UI running on a remote machine, forward the port over SSH (`ssh -L 8000:localhost:8000 <host>`) and open the printed access link locally.

The UI does not run request-provided shell setup or environment variables. Configure model credentials, dataset roots, and other environment values in the process that starts the TUI server.

## Features

- Model selection from all available models
- Task selection with search/filter
- Real-time command preview
- Live evaluation output streaming
- Start/Stop evaluation controls
- Configuration: batch size, limit, device, verbosity
- Log Viewer: browse saved runs, metrics, and samples from `./logs/`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Server health check |
| `/models` | GET | List available models |
| `/tasks` | GET | List available tasks |
| `/eval/preview` | POST | Generate command preview |
| `/eval/start` | POST | Start evaluation |
| `/eval/{job_id}/stream` | GET | Stream evaluation output (SSE) |
| `/eval/{job_id}/stop` | POST | Stop evaluation |
| `/logs/runs` | GET | List available evaluation runs under logs path |
| `/logs/runs/{run_id}/results` | GET | Load full results JSON for one run |
| `/logs/runs/{run_id}/samples/{task_name}` | GET | Paginated sample records for one task |

## File Structure

```
lmms_eval/tui/
├── __init__.py        # Python exports
├── cli.py             # lmms-eval-ui entry point
├── server.py          # FastAPI server
├── discovery.py       # Model/task discovery
├── README.md          # This file
└── web/               # React frontend
    ├── src/
    │   ├── App.tsx    # Main React component
    │   ├── main.tsx   # Entry point
    │   └── index.css  # Tailwind CSS
    ├── package.json
    ├── vite.config.ts
    └── dist/          # Built static files
```

## Development

For frontend development with hot reload:

```bash
# Terminal 1: Start backend server with a known token
export LMMS_EVAL_TUI_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
uv run uvicorn lmms_eval.tui.server:app --port 8000

# Terminal 2: Start Vite dev server
cd lmms_eval/tui/web
npm run dev
```

Then open http://localhost:8000/?token=$LMMS_EVAL_TUI_TOKEN once to store the access cookie, and use http://localhost:5173 (Vite proxies API requests to :8000)

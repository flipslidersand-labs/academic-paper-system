# academic-paper-system

Release type: `service`

Research paper knowledge base — PDF ingestion → hybrid search → structured summarization RAG (Python + FastAPI).

## Status / 現状

- Updated: 2026-12-27 / 更新日: 2026-12-27
- Stage: ingestion, search, summarization and the read-only clients (MCP server and `paper-kb` CLI) are implemented; no version has been tagged yet / 段階: 取り込み・検索・要約と、読み取り専用のクライアント(MCP サーバーと `paper-kb` CLI)まで実装済み。版のタグはまだ無い
- Next: merge #1095 (run the checks on dependency-update PRs), then check and settle the open update PR #1094 / 次にやること: #1095(依存更新の PR でも検査を走らせる)をマージし、続けて open の更新 PR #1094 を検査して片付ける

## Analysis / 分析

- [Analysis](docs/analysis.md) (Japanese): guidelines for changes, assessment, and improvements / 改修の指針・観点別の評価・改善点
- [Metrics](docs/metrics.csv): weekly commits, pull requests, and issues / 週ごとのコミット・PR・Issue など

## Documentation

The sections below are an overview. The documents in the table go deeper (written in Japanese).

| Document | Contents |
|----------|----------|
| [docs/manual.md](docs/manual.md) | Setup, daily operations and troubleshooting, with each command marked verified or unverified |
| [docs/spec/api.md](docs/spec/api.md) | Endpoints, scopes, parameters, status codes and error responses |
| [docs/spec/configuration.md](docs/spec/configuration.md) | Environment variables, defaults and startup validation |
| [docs/design.md](docs/design.md) | Components, ingest and search flows (diagrams), data model, constraints |
| [docs/adr/README.md](docs/adr/README.md) | Architecture decision records |
| [CHANGELOG.md](CHANGELOG.md) | Notable changes by category (no version has been tagged yet; all entries are under Unreleased) |

## Architecture

```
PDF upload
  → pdfplumber extraction
  → text chunking (512 words / 64 overlap, whitespace-separated)
  → multilingual-e5-base embeddings (768-d) via embedding-svc
  → Qdrant vector store  +  SQLite FTS5 (BM25)
  → RRF hybrid retrieval
  → Gemini / Ollama structured summarization
```

**Stack:** FastAPI · pdfplumber · Qdrant · SQLite FTS5 · Google Generative AI · Ollama · OpenTelemetry · Prometheus (`prometheus-fastapi-instrumentator`)

## API

Every endpoint except `GET /health` and the static UI at `/ui` requires the `X-API-Key` header when the
`API_KEY`, `API_KEYS` or `INGEST_API_KEY` env var is set (the server refuses to start when all three are unset, unless `AUTH_DISABLED=true` is set explicitly). Each key must be at least 16 characters long and contain no whitespace.

| Method | Path | Auth | Description |
|--------|------|------|-------------|
| `POST` | `/papers/ingest` | yes | Upload a PDF; returns **202 + `job_id`** and indexes in the background (`?wait=true` for synchronous 200) |
| `GET` | `/papers` | yes | List papers (paginated; `author`/`category` filters, `sort=ingested_at\|score`) |
| `GET` | `/papers/{id}` | yes | Paper detail |
| `GET` | `/papers/{id}/summary` | yes | Cached structured summary only (never triggers LLM generation) |
| `POST` | `/papers/{id}/summary` | yes | Generate the summary (cached unless `?force=true`) |
| `POST` | `/papers/score-all` | yes | Compute and store relevance scores for all papers |
| `POST` | `/papers/{id}/score` | yes | Compute and store the relevance score for one paper |
| `GET` | `/summaries` | yes | List summaries with paper metadata (`limit`/`offset`) |
| `POST` | `/jobs/summarize-all` | yes | Start a background job that summarizes papers (**202 + `job_id`**) |
| `GET` | `/jobs` | yes | List background jobs, newest first (`limit`/`offset`, in-memory jobs only; returns `total` + `jobs`) |
| `GET` | `/jobs/{id}` | yes | Poll a background job; `done` carries `result.paper_id`/`result.chunks`. `INGEST_API_KEY` can read only `ingest` jobs here (anything else: 403) |
| `GET` | `/search` | yes | Search (`mode=hybrid\|vector\|keyword\|nugget`) |
| `GET` | `/health` | no | Qdrant / embedding-svc reachability (**503** when degraded) |
| `GET` | `/stats` | yes | Counts: `papers`, `chunks`, `qdrant_points` |
| `GET` | `/metrics` | yes (**admin** scope) | Prometheus metrics (`prometheus-fastapi-instrumentator`). Requires a full-scope key (`API_KEY`/`API_KEYS`); `INGEST_API_KEY` gets 403 |
| `GET` | `/ui/` | no | Static frontend (`frontend/`, mounted only when that directory exists). Serves HTML/JS without a key; the page asks for the API key and sends it as `X-API-Key` on its API calls |

### Ingestion (async)

`POST /papers/ingest` accepts the upload, deduplicates by file hash (**409** if
already ingested), then extracts → chunks → embeds → upserts in the background,
returning **202** immediately:

```json
{ "job_id": "…", "paper_id": 1, "status": "pending" }
```

Poll `GET /jobs/{job_id}` until `status` is `done` (or `failed`). On `done`:

```json
{ "status": "done", "result": { "paper_id": 1, "chunks": 42, "status": "indexed" } }
```

Pass `?wait=true` to process synchronously and receive the indexed result (200)
in one call. Intended for small inputs and tests. The collector scripts do not use
it: they submit without `wait`, receive 202, and poll `GET /jobs/{job_id}`
(see `submit_and_wait` in `scripts/ingest_client.py`).

### Search modes

- **hybrid** — RRF fusion of BM25 (FTS5) + vector scores
- **keyword** — BM25 only (fast, offline)
- **vector** — semantic similarity only
- **nugget** — hybrid retrieval, then only the sentences most relevant to the query are kept from each chunk (shorter context for LLM callers)

### Summary response schema

```json
{
  "objective": "...",
  "method": "...",
  "results": "...",
  "limitations": "...",
  "keywords": ["deep learning", "..."],
  "cached": false
}
```

## Use from Claude (MCP)

`academic_paper_mcp` is a read-only [MCP](https://modelcontextprotocol.io) server over the REST API, so Claude can search the knowledge base and read stored summaries during a conversation. It exposes five tools: `search_papers` (default mode `nugget`), `get_paper`, `get_summary`, `list_papers` and `library_stats`. It only issues GET requests and never ingests, summarizes or scores. The API has no read-only key yet (`API_KEY` / `API_KEYS` carry every scope), so the key you give it is as powerful as the server's own; use it only from a machine you trust.

```bash
pip install -e ".[mcp]"          # in the environment that will run the server
claude mcp add academic-papers \
  -e PAPER_API_URL=http://localhost:8020 -e PAPER_API_KEY=<API key> \
  -- /path/to/.venv/bin/python -m academic_paper_mcp
```

`PAPER_API_URL` defaults to `http://localhost:8020`. Leave `PAPER_API_KEY` empty only when the server runs with `AUTH_DISABLED=true`. The server talks to your API over stdio, so it works with Claude Code on the same machine; it is not exposed to claude.ai. The MCP package is not part of the Docker image.

## Automated collection

Besides manual PDF upload, `scripts/` collects papers from external sources and
ingests them through `POST /papers/ingest` (the scripts only talk to the API
over HTTP):

| Script | Source |
|--------|--------|
| `scripts/arxiv_collect.py` | arXiv (`--categories`, `--max`, `--from-date`, `--until-date`) |
| `scripts/pubmed_collect.py` | PubMed |
| `scripts/openalex_collect.py` | OpenAlex |
| `scripts/semantic_scholar_collect.py` | Semantic Scholar |

All collectors accept `--api-url` (default `http://localhost:8020`) and
`--summary-file` (write a run summary JSON); run `python scripts/<name>.py --help`
for the full option list. When `API_KEY` is set on the server, export the same
value as `PAPER_API_KEY` for the scripts.

The daily collection job is run by a private ops repo that invokes these scripts against the API
(see "Scheduled jobs" below); it then triggers bulk summarization (`POST /jobs/summarize-all`) and
scoring (`POST /papers/score-all`). The schedule and runner are defined there, not in this repo.

## Scoring & Portfolio

- **Scoring** (`academic_paper/scorer.py`): `score = freshness (0-0.5) + category match (0-0.5)`.
  Freshness decays exponentially with a 30-day half-life; category match is the
  fraction of preferred categories present. Preferred categories come from the
  `PREFERRED_CATEGORIES` env var (default `cs.AI,cs.LG,cs.CL`).
- **Portfolio** (`scripts/generate_portfolio.py`): fetches papers sorted by score
  from the API and writes a static site (`index.html`, `papers.json`) to
  `--output-dir` (default `docs`):

  ```bash
  python scripts/generate_portfolio.py --api-url http://localhost:8020 --output-dir docs
  ```

  The weekly publish job now lives in the private ops repo (see "Scheduled jobs" below);
  it no longer commits `docs/` here.

## CI workflows

| Workflow | Trigger | Purpose |
|----------|---------|---------|
| `.github/workflows/ci.yml` | push / pull_request to `main`, manual | `test` (pytest + ruff via the shared reusable workflow, coverage threshold 94%), `docker-build` (compose validation and image build), `gitleaks` (secret scan). ruff is pinned, see "ruff version pin" |
| `.github/workflows/license-check.yml` | push, pull_request (dependency files only) | `pip-licenses` allow-list check for runtime and dev installs; `fpdf2` is the only exception, see "Third-party licenses" |
| `.github/workflows/lock-update.yml` | weekly cron (Mon 03:00 JST) + manual | Runs `scripts/update-lock.sh --upgrade` and opens a PR with the new `requirements.lock`. CI is started explicitly via `workflow_dispatch`, because pushes made with `GITHUB_TOKEN` do not trigger workflows |
| `.github/workflows/vuln-scan.yml` | push, pull_request, weekly cron (Mon 03:00 UTC), manual | `pip-audit` on the hash-pinned `requirements.lock` plus a Trivy scan of the Docker image (#350) |

## Setup

```bash
cp .env.example .env   # configure embedding-svc, Qdrant, Gemini API key
pip install -e ".[dev]"
uvicorn academic_paper.server:app --reload --port 8020
```

Key env vars: `API_KEY` / `API_KEYS` (full-scope keys), `INGEST_API_KEY` (ingest scope; also `GET /jobs/{id}` for `ingest` jobs only, so a collector can poll; rotate by swapping it after updating the collector's `PAPER_API_KEY`), `EMBEDDING_SVC_URL`, `QDRANT_URL`, `GOOGLE_API_KEY`, `OLLAMA_URL`, `SUMMARIZE_TOTAL_TIMEOUT`, `LOG_FORMAT`  
See `.env.example` for the full list.

### Docker Compose

The `paper-rag` container runs as a non-root user (uid `10001`, #426). Since
`docker-compose.yml` bind-mounts `./data:/data` for the SQLite DB, that host
directory must be writable by uid `10001` before the first `docker-compose up`:

```bash
mkdir -p data
sudo chown -R 10001:10001 data/
cp .env.example .env    # configure embedding-svc, Qdrant, Gemini API key
docker compose up -d
curl http://localhost:8020/health
```

Qdrant runs with API-key auth enabled (#657). Set `QDRANT_API_KEY` in `.env`
(one value, used for both the Qdrant server and `paper-rag`); Compose refuses to
start Qdrant if it is empty. Generate one with e.g. `openssl rand -hex 32`.
The Qdrant image is pinned to a tag plus digest; Dependabot updates it.

`qdrant_storage`/`qdrant_snapshots` are created automatically by Compose on
first run. To reuse an existing volume on a given host instead, add a
`docker-compose.override.yml` (already gitignored):

```yaml
volumes:
  qdrant_storage:
    name: <existing-volume-name>
    external: true
  qdrant_snapshots:
    name: <existing-volume-name>
    external: true
```

## Test

```bash
pytest
```

### ruff version pin

ruff is pinned in three places that must match: `pyproject.toml` (dev extra
`ruff==X`), `.github/workflows/ci.yml` (`ruff-version`) and
`.pre-commit-config.yaml` (`rev: vX`). `tests/test_ruff_pin_sync.py` fails when
they drift (e.g. a Dependabot bump of only `pyproject.toml`), so bump all three
in the same PR.

## License

MIT

### Third-party licenses

- Runtime dependencies (`requirements.lock`, what the Docker image ships) are all
  permissive (MIT / BSD / Apache-2.0 / ISC / PSF; `certifi` is MPL-2.0).
- **Dev-only exception:** `fpdf2` (LGPL-3.0, optional `dev` extra) is used only by
  tests to generate sample PDFs. It is not in `requirements.lock`, not installed in
  the Docker image, and not part of the built wheel, so it is never distributed.
  `pip install academic-paper-system[dev]` does install it into your dev environment.
- `license-check.yml` (see "CI workflows") enforces an SPDX-style allow-list with
  `pip-licenses` for both runtime and dev installs; `fpdf2` is the sole listed exception.
  Adding another copyleft package makes the check fail.

## Scheduled jobs

The daily arXiv collection, the weekly portfolio publish and their watchdog run from a private ops repo on a
self-hosted runner. The watchdog check logic (`scripts/watchdog_check.py`) stays in this repo. Every `runs-on:` in this repo's workflows is `${{ vars.GATE_RUNNER }}`, with no default and no
runner name in the code. Which runner that is comes from the repository variable, not from this repo's code
(`docker-build` and `trivy-image` use docker, so the value must be a runner with a docker socket).

## 設計判断 / Architecture decisions

[ADR 一覧](docs/adr/README.md) — 設計判断、根拠資料、未決定事項。

---

# academic-paper-system(日本語)

リリース種別: `service`

論文ナレッジベースです。PDF の取り込み → ハイブリッド検索 → 構造化要約までを行う RAG サービスです(Python + FastAPI)。

## ドキュメント

| 文書 | 内容 |
|------|------|
| [docs/manual.md](docs/manual.md) | 導入・日常操作・トラブル時の手順(各コマンドに「確認済み」「未検証」を明記) |
| [docs/spec/api.md](docs/spec/api.md) | API 仕様(エンドポイント、スコープ、パラメータ、ステータス、エラー) |
| [docs/spec/configuration.md](docs/spec/configuration.md) | 設定仕様(環境変数、既定値、起動時の検証) |
| [docs/design.md](docs/design.md) | 設計書(構成・取り込みと検索の流れの図、データモデル、制約) |
| [docs/adr/README.md](docs/adr/README.md) | 設計判断の記録(ADR) |
| [CHANGELOG.md](CHANGELOG.md) | 主な変更の履歴(カテゴリ別。版のタグはまだ無く、すべて Unreleased に載っています) |

## 構成

```
PDF アップロード
  → pdfplumber でテキスト抽出
  → チャンク分割(512 語 / 重なり 64)
  → embedding-svc で multilingual-e5-base の埋め込み(768 次元)
  → Qdrant(ベクトル)+ SQLite FTS5(BM25)
  → RRF によるハイブリッド検索
  → Gemini / Ollama による構造化要約
```

スタック: FastAPI・pdfplumber・Qdrant・SQLite FTS5・Google Generative AI・Ollama・OpenTelemetry・Prometheus

## API の要点

- `GET /health` と静的 UI(`/ui`)以外は、`X-API-Key` ヘッダーが必要です。認証キー(`API_KEY` など)が無いとサーバーは起動しません。認証なしで動かすには `AUTH_DISABLED=true` を明示します。キーは 16 文字以上で、空白を含められません。
- `POST /papers/ingest` は 202 と `job_id` を返し、バックグラウンドで取り込みます。`GET /jobs/{job_id}` で完了を確認します(`?wait=true` なら同期)。
- `GET /search` は `mode=hybrid|vector|keyword|nugget` を選べます。`keyword` は embedding-svc と Qdrant が無くても動きます。
- 要約は `POST /papers/{id}/summary` で生成し、`GET /papers/{id}/summary` は保存済みのものだけを返します。
- 全エンドポイントの表は、上の英語の「API」節と [docs/spec/api.md](docs/spec/api.md) にあります。

## Claude から使う(MCP)

`academic_paper_mcp` は、REST API を包む読み取り専用の [MCP](https://modelcontextprotocol.io) サーバーです。Claude が会話の中で、知識ベースの検索と保存済み要約の参照を行えます。ツールは `search_papers`(既定は `nugget` モード)、`get_paper`、`get_summary`、`list_papers`、`library_stats` の 5 つです。GET しか呼ばず、取り込み・要約生成・スコア計算はしません。ただし API にはまだ読み取り専用のキーが無く(`API_KEY` / `API_KEYS` は全権)、渡すキーはサーバー自身のキーと同じ強さになります。信頼できるマシンだけで使ってください。

手順は、上の英語の「Use from Claude (MCP)」の節にあるコマンドのとおりです(`pip install -e ".[mcp]"` のあと `claude mcp add`)。stdio で動くため、同じマシンの Claude Code から使います。claude.ai には公開しません。Docker イメージには含めません。

## セットアップ

```bash
cp .env.example .env   # embedding-svc・Qdrant・Gemini の API キーを設定する
pip install -e ".[dev]"
uvicorn academic_paper.server:app --reload --port 8020
```

Docker Compose での起動、非 root(uid 10001)の注意、`QDRANT_API_KEY` の設定は、上の英語の「Docker Compose」節と [docs/manual.md](docs/manual.md) を参照してください。環境変数の一覧は [docs/spec/configuration.md](docs/spec/configuration.md) にあります。

## 運用上の注意

- 単一プロセス・単一ワーカー前提です。`uvicorn --workers>1` やレプリカ増設には対応していません(ジョブ状態の正本がプロセス内メモリのため。[ADR](docs/adr/20261127-02-single-process-job-store.md))。
- 日次の論文収集と週次のポートフォリオ公開は、非公開の ops リポから実行します。このリポの workflow の `runs-on:` はすべて `${{ vars.GATE_RUNNER }}` で、どのランナーかはリポジトリ変数が決めます(コードにランナー名は書きません)。

## ライセンス

MIT(サードパーティのライセンスは、上の英語の「License」節を参照)

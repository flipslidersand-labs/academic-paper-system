# Changelog

All notable changes to this project are documented in this file.

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
Versioning: [Semantic Versioning](https://semver.org/)

> No version has been tagged yet. The entries below summarize the git history up to the first release.

---

## [Unreleased]

### Added

- Core ingestion pipeline: PDF text extraction (pdfplumber), chunking, embeddings through the embedding service, and storage in Qdrant and SQLite, behind a FastAPI server with `POST /papers/ingest` and `GET /papers`.
- Asynchronous ingestion: `POST /papers/ingest` returns 202 with a `job_id` and indexes in the background (`?wait=true` for synchronous use), with compensation of partial failures (orphan vectors removed, failed papers can be re-ingested), file-hash deduplication, and an `arxiv_id` column with arXiv watermark matching.
- Search: vector search, SQLite FTS5 keyword search (BM25), RRF hybrid search, and a `nugget` mode that extracts BM25 plus embedding-scored snippets.
- Structured summarization: RAG prompt construction with structured JSON output, Gemini and Ollama clients with fallback and explicit provider selection (`LLM_PROVIDER`, `GEMINI_MODEL`), cached summaries, and `POST /papers/{id}/summary` separated from the read-only `GET`.
- Background jobs: bulk summarization (`POST /jobs/summarize-all`), job listing with pagination, and jobs persisted in SQLite.
- Scoring and portfolio: relevance score (freshness plus category match), score endpoints, author/category filters and a summaries list endpoint, and a static portfolio site generator with a weekly publish workflow.
- Automated collection: arXiv, PubMed, OpenAlex and Semantic Scholar collector scripts with date-range options, shared helpers, a daily collection workflow with bulk summarization and notifications, and a scheduled-workflow watchdog.
- Web UI: an Alpine.js paper browser with hybrid search, sending `X-API-Key` on all API calls, with pinned assets (SRI) and bundled CSS.
- Authentication: `X-API-Key` auth, per-endpoint scopes via `require_scope`, multiple keys for rotation (`API_KEYS`), and an ingest-only `INGEST_API_KEY`.
- Observability: OpenTelemetry instrumentation, structured JSON logging (`LOG_FORMAT`, `LOG_LEVEL`), a Prometheus `/metrics` endpoint, a startup health probe, and `GET /health` and `GET /stats`.
- Deployment: multi-stage Dockerfile with a healthcheck and a non-root user, Docker Compose with Qdrant (API-key auth, pinned image digest), and hash-pinned lock files for runtime and development dependencies with an update script.
- Configuration: a cached `get_settings()` with numeric constraints and placeholder validation, and a documented `.env.example`.
- Tests and CI: unit and integration tests across the server, collectors, search, summarizer and vector store; a coverage threshold in CI; pre-commit with ruff; gitleaks, pip-audit, Trivy and license checks; a weekly lock-update workflow; and Dependabot configuration.
- Documentation: README with architecture, API table and search modes, a retroactive ADR for RRF search fusion, and developer notes in `CLAUDE.md`.
- Added the `paper-kb` command-line client, which only issues read (`GET`) requests, and let users override its profiles with their own `profiles.toml`. ([#996](https://github.com/flipslidersand-labs/academic-paper-system/pull/996), [#997](https://github.com/flipslidersand-labs/academic-paper-system/pull/997)).
- `api_key`, `ingest_api_key` and every entry of `api_keys` must now be at least 16 characters long and contain no whitespace; the server refuses to start otherwise (error messages do not include the key). Check existing keys before deploying. ([#1066](https://github.com/flipslidersand-labs/academic-paper-system/pull/1066)).
- The vulnerability-scan workflow now opens a GitHub Issue (or comments on the open one) when a scan fails on `main`, on schedule or on manual dispatch. This only takes effect when the repository variable `VULN_SCAN_ENFORCE` is `true`. ([#1069](https://github.com/flipslidersand-labs/academic-paper-system/pull/1069)).

### Changed

- The ingest-only key can now read its own ingest jobs through `GET /jobs/{job_id}`. Keys without read scope get 403 for unknown ids and for jobs of other kinds; `GET /jobs` still requires read scope. ([#1067](https://github.com/flipslidersand-labs/academic-paper-system/pull/1067)).
- `GET /health` no longer returns `embedding_svc_reason`; the reason is written to the server log instead. The response contains only `status`, `qdrant` and `embedding_svc`. ([#1044](https://github.com/flipslidersand-labs/academic-paper-system/pull/1044)).
- At startup the server now loads at most the latest 1000 finished jobs (all pending and running jobs are still loaded and reconciled), which shortens startup with a large job history. ([#1061](https://github.com/flipslidersand-labs/academic-paper-system/pull/1061)).
- Internal refactors with no API change: the `server` module factory, ingest service and job-state consolidation, and removal of unused constants, arguments and re-exports, plus extraction of shared client code ([#992](https://github.com/flipslidersand-labs/academic-paper-system/pull/992), [#995](https://github.com/flipslidersand-labs/academic-paper-system/pull/995), [#1019](https://github.com/flipslidersand-labs/academic-paper-system/pull/1019), [#1020](https://github.com/flipslidersand-labs/academic-paper-system/pull/1020), [#1021](https://github.com/flipslidersand-labs/academic-paper-system/pull/1021), [#1027](https://github.com/flipslidersand-labs/academic-paper-system/pull/1027), [#1048](https://github.com/flipslidersand-labs/academic-paper-system/pull/1048), [#1049](https://github.com/flipslidersand-labs/academic-paper-system/pull/1049), [#1052](https://github.com/flipslidersand-labs/academic-paper-system/pull/1052), [#1079](https://github.com/flipslidersand-labs/academic-paper-system/pull/1079)).

### Security

- Fixed a fail-open authentication path: the server refuses to start without `API_KEY` unless `AUTH_DISABLED=true` is set explicitly. Read endpoints, job endpoints, `/summaries`, `/stats` and `/metrics` now require authentication, keys are compared in constant time (as UTF-8 bytes), and `/metrics` requires an admin-scope key.
- Hardened PDF download in collectors: SSRF guard for unsafe URLs, closed redirect bypass and DNS-rebinding gaps, size limits, strict content-type and magic-number checks, and proxy environment variables ignored.
- Bounded resource use to limit denial of service: wall-clock timeout on PDF extraction, streaming upload size checks (50 MB default limit), a cap on search query length, and timeouts on all external clients and the summarizer.
- Used `defusedxml` for XML parsing to prevent entity-expansion attacks.
- Prompt-injection hardening for summarization: PDF text is wrapped in delimiter tags with a defensive instruction, length limits and output validation.
- Stopped exposing raw exception text in job and score errors; sanitized upload filenames and control characters in metadata; redacted API keys in error output and passed collector keys by environment instead of command-line arguments.
- Restricted the public portfolio output to an allow-list of fields, and stopped publishing partial data when a fetch fails.
- Stopped exposing API docs without authentication and added security headers to `/ui`.
- Fixed an argparse injection through unquoted workflow expansion and removed direct shell interpolation of workflow inputs.
- Container and dependency hardening: non-root container user, pinned image versions and digests, refreshed base images and dependencies (including `pillow`, `urllib3` and `certifi`) to clear audit findings, least-privilege workflow permissions, and SHA-pinned GitHub Actions.
- `POST /papers/ingest` now checks the API key before the request body is read, through the `PreAuthBodyGuard` middleware. Previously an unauthenticated client could make the server read and write the whole body to a temporary file before receiving 401 ([#900](https://github.com/flipslidersand-labs/academic-paper-system/pull/900)).
- Removed control characters from collector log labels and exception text, closing a remaining log-forging path ([#901](https://github.com/flipslidersand-labs/academic-paper-system/pull/901)).
- Upgraded `libzstd1` in the runtime image to clear a HIGH finding reported by Trivy ([#898](https://github.com/flipslidersand-labs/academic-paper-system/pull/898)).
- The weekly lock-update workflow no longer leaves a write-scoped token in `.git/config` while dependencies are resolved; the token is used only for the final push ([#902](https://github.com/flipslidersand-labs/academic-paper-system/pull/902)).
- Removed a migration-record JSON with internal columns from the published `docs/`, added a test that rejects internal columns in any `docs/*.json`, and regenerated `docs/papers.json` with the allow-listed columns only ([#894](https://github.com/flipslidersand-labs/academic-paper-system/pull/894), [#904](https://github.com/flipslidersand-labs/academic-paper-system/pull/904)).
- An authenticated `POST /papers/ingest` whose `Content-Length` exceeds `MAX_UPLOAD_MB` (plus a 1 MiB margin for multipart overhead) is now rejected with 413 before the body is read. Chunked uploads without a length are still stopped by the byte count in the upload stream ([#915](https://github.com/flipslidersand-labs/academic-paper-system/pull/915)).
- When no API key is configured (`AUTH_DISABLED`), non-GET/HEAD/OPTIONS requests whose `Origin` differs from `Host` are rejected with 403, so other websites cannot write through a browser. Requests without `Origin` (curl, scripts) and same-origin requests still pass. ([#1044](https://github.com/flipslidersand-labs/academic-paper-system/pull/1044)).
- Chunked ingest uploads without a `Content-Length` (or with an understated one) are now cut off with 413 once they exceed the upload limit plus margin, instead of being read in full. ([#1070](https://github.com/flipslidersand-labs/academic-paper-system/pull/1070)).
- The `/ui` Content-Security-Policy no longer allows `unsafe-eval` or `cdn.jsdelivr.net`: Alpine.js is now vendored as its CSP build and `script-src` is limited to `self` and the hash of the inline script. ([#1064](https://github.com/flipslidersand-labs/academic-paper-system/pull/1064)).
- Closed two SSRF guard gaps in collector PDF downloads: non-ASCII (IDN) hosts are now validated and pinned under the name the HTTP client actually connects to, and IPv6 addresses embedding an IPv4 address are checked against that IPv4 address. ([#1086](https://github.com/flipslidersand-labs/academic-paper-system/pull/1086)).
- The SSRF guard now rejects multicast addresses (IPv4, IPv6 and IPv4-mapped), which Python reports as global. ([#1084](https://github.com/flipslidersand-labs/academic-paper-system/pull/1084)).
- Upgraded `libc6`/`libc-bin`, OpenSSL packages (QUIC denial of service) and `login.defs`/`passwd` in the runtime image to clear HIGH findings reported by Trivy. ([#999](https://github.com/flipslidersand-labs/academic-paper-system/pull/999), [#1026](https://github.com/flipslidersand-labs/academic-paper-system/pull/1026), [#1087](https://github.com/flipslidersand-labs/academic-paper-system/pull/1087)).
- The Trivy image used by the vulnerability scan is now pinned by `@sha256` digest. ([#974](https://github.com/flipslidersand-labs/academic-paper-system/pull/974)).
- The weekly lock-update workflow now resolves dependencies in a read-only job and uses the write-scoped token only in a separate publish job that installs and runs no packages. ([#1046](https://github.com/flipslidersand-labs/academic-paper-system/pull/1046)).

### Fixed

- Search correctness: escaped FTS5 queries and `LIKE` wildcards in author filters, exact category matching, deterministic ordering with a primary-key tiebreaker, BM25 IDF computed from document frequency, punctuation-aware tokenization, and handling of chunks with missing payloads or orphan Qdrant points.
- Ingestion robustness: temporary PDF files are always removed, a pending ingest returns 409, jobs and papers no longer stick in running/pending after failures or cancellation, and embedding/chunk count mismatches raise errors instead of being silently truncated.
- Error classification: dependency failures map to 502/503, input errors to 400, timeouts to 504 and unexpected errors to 500, including Gemini API errors and invalid LLM or embedding responses; `/health` returns 503 when degraded.
- Concurrency and event-loop blocking: blocking SQLite, hashing and file operations moved off the event loop, serialized job persistence per job id, atomic check-then-create in the job store, WAL mode with a busy timeout, and fixed connection handling around LLM calls.
- Summarizer fixes: robust JSON extraction from LLM output, null fields no longer stored as the string "null", real embeddings instead of dummy vectors, a bounded overall timeout, and dedicated errors when no usable chunks exist.
- Collector fixes: search API failures no longer report success, retries on 429 and 5xx, `Retry-After` handling, PubMed date and error-body handling, correct arXiv detail links, and fixed one-sided date ranges.
- Scoring and validation: future publication dates clamp to a freshness of 0.5, out-of-range `published_date` values are rejected, and metadata is validated at ingest and in collector CLIs.
- Workflow fixes: daily collection continues after an ingest failure, failures are surfaced, workflow runs are bounded with concurrency groups and timeouts, and portfolio publishing no longer commits empty output.
- Refactoring for maintainability: the server was split into routers and service layers (ingest, summary, search), settings access moved to `get_settings()`, raw SQL moved into the database module, and duplicated collector and retry logic was consolidated.
- A failed ingest job is no longer visible with `status=failed` and `finished_at=null` while the compensation steps run ([#903](https://github.com/flipslidersand-labs/academic-paper-system/pull/903)).
- When an ingest is cancelled after the database write has completed, the job error now says the paper is indexed instead of leaving the mismatch silent ([#896](https://github.com/flipslidersand-labs/academic-paper-system/pull/896)).
- Jobs that were still pending or running when the server restarted are marked `failed` with a `finished_at` timestamp, so they count toward the in-memory retention limit and no longer show `status=failed` with `finished_at=null` ([#914](https://github.com/flipslidersand-labs/academic-paper-system/pull/914)).
- Re-ingesting a failed paper now validates the metadata before deleting the old row, so a 422 for invalid `authors` or `categories` no longer removes the failed paper and its chunks and summary ([#917](https://github.com/flipslidersand-labs/academic-paper-system/pull/917)).
- Changing the author or category filter in the UI now returns to the first page instead of showing an empty list when a later page was open ([#916](https://github.com/flipslidersand-labs/academic-paper-system/pull/916)).
- CI, vulnerability-scan and license-check runs on `main` are no longer cancelled by a later push; cancellation now applies to pull requests only ([#918](https://github.com/flipslidersand-labs/academic-paper-system/pull/918)).
- Qdrant failures caused by a dropped keep-alive connection (`RemoteProtocolError`, including when wrapped by the Qdrant client or timeouts) are now retried, and a final failure is classified as 503 instead of 502. ([#971](https://github.com/flipslidersand-labs/academic-paper-system/pull/971), [#975](https://github.com/flipslidersand-labs/academic-paper-system/pull/975), [#1000](https://github.com/flipslidersand-labs/academic-paper-system/pull/1000), [#1007](https://github.com/flipslidersand-labs/academic-paper-system/pull/1007)).
- Vector search no longer returns Qdrant points that have no row in `chunks` (for example after a failed compensation). ([#1040](https://github.com/flipslidersand-labs/academic-paper-system/pull/1040)).
- Vector, hybrid and nugget searches return an empty result instead of 502 when the Qdrant collection does not exist yet. ([#1045](https://github.com/flipslidersand-labs/academic-paper-system/pull/1045)).
- Qdrant payloads now carry `page_start`; existing papers need re-ingestion to get it. ([#1045](https://github.com/flipslidersand-labs/academic-paper-system/pull/1045)).
- `published_date` is validated against the UTC date rather than the server-local date, and the MCP server turns non-JSON 200 responses into a short tool error. ([#1045](https://github.com/flipslidersand-labs/academic-paper-system/pull/1045)).
- `GET /search` no longer returns 500 when the query contains a NUL character, and keyword search no longer returns failed or pending papers. ([#1089](https://github.com/flipslidersand-labs/academic-paper-system/pull/1089), [#986](https://github.com/flipslidersand-labs/academic-paper-system/pull/986)).
- `POST /papers/{id}/summary` returns 404 for papers whose status is not `indexed` (even if a summary is cached), and falls back to database chunks when Qdrant returns an empty result. ([#1043](https://github.com/flipslidersand-labs/academic-paper-system/pull/1043)).
- `NULL` summary columns are returned as defaults (empty string or list), and a single row with a broken JSON column no longer breaks listings, job loading or startup. ([#982](https://github.com/flipslidersand-labs/academic-paper-system/pull/982), [#991](https://github.com/flipslidersand-labs/academic-paper-system/pull/991)).
- `list_summaries` reads its `COUNT` and `SELECT` from the same snapshot, and the author filter now matches non-ASCII author names. ([#1050](https://github.com/flipslidersand-labs/academic-paper-system/pull/1050), [#1018](https://github.com/flipslidersand-labs/academic-paper-system/pull/1018)).
- Ingest stores chunks and marks the paper `indexed` in one transaction. ([#1001](https://github.com/flipslidersand-labs/academic-paper-system/pull/1001)).
- Cancelling an ingest no longer leaves papers stuck: a cancel while the paper is being registered, or right after registration, marks the pending row `failed` so re-uploading no longer returns 409, and a `wait=true` ingest cancelled after `indexed` no longer marks the paper `failed`. ([#983](https://github.com/flipslidersand-labs/academic-paper-system/pull/983), [#985](https://github.com/flipslidersand-labs/academic-paper-system/pull/985), [#1058](https://github.com/flipslidersand-labs/academic-paper-system/pull/1058)).
- `summarize-all` is started with `asyncio.create_task`, so a failure while starting no longer leaves the job pending; cancelling `run_summarize_all` ends the job as `failed`, and startup reconciliation keeps an existing `finished_at`. ([#1059](https://github.com/flipslidersand-labs/academic-paper-system/pull/1059), [#980](https://github.com/flipslidersand-labs/academic-paper-system/pull/980), [#984](https://github.com/flipslidersand-labs/academic-paper-system/pull/984)).
- The UI discards stale summary and search responses and shows an empty state for searches with no results. ([#969](https://github.com/flipslidersand-labs/academic-paper-system/pull/969)).
- Collectors: non-JSON 200 responses from OpenAlex and Semantic Scholar are treated as fetch errors, Semantic Scholar papers with an empty `openAccessPdf.url` are skipped, `download_pdf` rejects empty 200 bodies, and arXiv ID verification no longer breaks on version stripping of old-style IDs. ([#970](https://github.com/flipslidersand-labs/academic-paper-system/pull/970), [#977](https://github.com/flipslidersand-labs/academic-paper-system/pull/977), [#981](https://github.com/flipslidersand-labs/academic-paper-system/pull/981), [#979](https://github.com/flipslidersand-labs/academic-paper-system/pull/979)).
- An unexpected 200 body from Ollama now raises an LLM output error (502). ([#978](https://github.com/flipslidersand-labs/academic-paper-system/pull/978)).
- `ingest_client` caps each polling timeout by the remaining time. ([#1041](https://github.com/flipslidersand-labs/academic-paper-system/pull/1041)).
- CI, vulnerability-scan and license-check workflows now use a per-commit concurrency group on push, so runs for consecutive merges to `main` are no longer replaced while waiting. ([#1017](https://github.com/flipslidersand-labs/academic-paper-system/pull/1017), [#1022](https://github.com/flipslidersand-labs/academic-paper-system/pull/1022)).
- Pinned `google-genai` below version 3: 3.x raises `httpx2` exceptions, which the Gemini retry and the 502/503 error classification do not recognise yet. ([#1093](https://github.com/flipslidersand-labs/academic-paper-system/pull/1093)).

### Removed

- Unused wrapper functions and imports in `academic_paper/server.py` left over from the router and service split; the tests that called them now call the service layer directly ([#919](https://github.com/flipslidersand-labs/academic-paper-system/pull/919)).

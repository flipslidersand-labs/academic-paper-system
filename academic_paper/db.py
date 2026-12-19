"""SQLite database module for academic paper system."""

import dataclasses
import functools
import json
import logging
import re
import sqlite3
from contextlib import contextmanager
from datetime import UTC, datetime

from academic_paper.arxiv_ids import ARXIV_ID_PATTERN
from academic_paper.models import PaperSummary

# Column lists derived from PaperSummary. Only trusted in-code names ever reach
# the SQL strings below (no user input). The CREATE TABLE DDL stays hand-written
# on purpose (schema changes belong to migrations); a test checks it matches.
SUMMARY_FIELDS = tuple(PaperSummary.model_fields)
SUMMARY_TEXT_FIELDS = tuple(n for n, f in PaperSummary.model_fields.items() if f.annotation is str)
SUMMARY_COLUMNS = (*SUMMARY_FIELDS, "raw_json", "created_at")

logger = logging.getLogger(__name__)


def _rollback_on_error(func):
    """Roll back the connection's open transaction if a write function raises (#309).

    The save_*/upsert_job writers only commit on success; without this a failed
    statement (UNIQUE/FK violation, ...) leaves the implicit transaction open,
    pinning the WAL write lock until the connection is closed. conn is always
    the first positional argument.
    """

    @functools.wraps(func)
    def wrapper(conn, *args, **kwargs):
        try:
            return func(conn, *args, **kwargs)
        except BaseException:
            conn.rollback()
            raise

    return wrapper


def get_connection(db_path: str) -> sqlite3.Connection:
    """Get SQLite connection with foreign keys, WAL, and busy timeout enabled.

    WAL lets readers proceed while a writer holds the lock, and busy_timeout
    makes concurrent writers wait instead of failing immediately with
    "database is locked" — important now that background ingest jobs hold
    connections across awaits.
    """
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def db_connection(db_path: str):
    """Context manager that opens a connection and guarantees close on exit."""
    conn = get_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()


@contextmanager
def _read_snapshot(conn: sqlite3.Connection, caller: str):
    """Run several reads against one snapshot (COUNT + paginated SELECT).

    Python's sqlite3 module doesn't open an implicit transaction for SELECTs,
    so open an explicit deferred one and roll it back on exit. If the caller
    already holds a transaction, that one provides the same guarantee and is
    left untouched.
    """
    started_transaction = not conn.in_transaction
    if started_transaction:
        conn.execute("BEGIN DEFERRED")
    else:
        # Not ours to close, but a leaked failed-write transaction would also
        # land here and pin the write lock (#309) — make it visible.
        logger.warning("%s called inside an existing transaction; assuming caller-managed", caller)
    try:
        yield
    finally:
        if started_transaction:
            conn.rollback()


def init_db(db_path: str) -> None:
    """Initialize database schema (idempotent).

    Creates tables: papers, chunks, summaries, jobs, and FTS5 virtual table.
    Runs ALTER TABLE migrations for columns added after v1.
    """
    with db_connection(db_path) as conn:
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS papers (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_name TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                title TEXT,
                authors TEXT,
                year INTEGER,
                pages INTEGER,
                ingested_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending'
            )
        """)

        # Migration: add columns introduced after v1
        _migrate_add_columns(
            cursor,
            "papers",
            [
                ("categories", "TEXT"),
                ("published_date", "TEXT"),
                ("source", "TEXT"),
                ("score", "REAL"),
                ("arxiv_id", "TEXT"),
            ],
        )

        # Backfill arxiv_id for rows ingested before the column existed (#163).
        for row_id, file_name in cursor.execute(
            "SELECT id, file_name FROM papers WHERE arxiv_id IS NULL AND file_name LIKE 'arxiv\\_%' ESCAPE '\\'"
        ).fetchall():
            arxiv_id = arxiv_id_from_file_name(file_name)
            if arxiv_id:
                cursor.execute("UPDATE papers SET arxiv_id = ? WHERE id = ?", (arxiv_id, row_id))

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL REFERENCES papers(id),
                chunk_index INTEGER NOT NULL,
                page_start INTEGER,
                page_end INTEGER,
                text TEXT NOT NULL,
                token_count INTEGER,
                qdrant_id TEXT NOT NULL UNIQUE,
                UNIQUE (paper_id, chunk_index)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                paper_id INTEGER NOT NULL UNIQUE REFERENCES papers(id),
                model TEXT NOT NULL,
                objective TEXT,
                method TEXT,
                results TEXT,
                limitations TEXT,
                keywords TEXT,
                raw_json TEXT,
                created_at TEXT NOT NULL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL DEFAULT 'pending',
                kind TEXT NOT NULL DEFAULT '',
                total INTEGER NOT NULL DEFAULT 0,
                processed INTEGER NOT NULL DEFAULT 0,
                failed INTEGER NOT NULL DEFAULT 0,
                errors TEXT NOT NULL DEFAULT '[]',
                started_at REAL NOT NULL,
                finished_at REAL
            )
        """)

        # Migrations: kind for databases created before it existed; result
        # persists Job.result (paper_id/chunks/status for completed ingest
        # jobs) so a restart doesn't null it out (#416).
        _migrate_add_columns(cursor, "jobs", [("kind", "TEXT NOT NULL DEFAULT ''"), ("result", "TEXT")])

        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                text,
                content='chunks',
                content_rowid='id',
                tokenize='unicode61'
            )
        """)

        conn.commit()


_ARXIV_FILE_NAME_RE = re.compile(rf"^arxiv_({ARXIV_ID_PATTERN})(?:v\d+)?\.pdf$")


def arxiv_id_from_file_name(file_name: str) -> str | None:
    """Extract the bare arXiv ID (no version) from an `arxiv_<id>vX.pdf` file name."""
    m = _ARXIV_FILE_NAME_RE.match(file_name)
    return m.group(1) if m else None


def _migrate_add_columns(cursor: sqlite3.Cursor, table: str, columns: list[tuple[str, str]]) -> None:
    """Add columns to a table if they don't already exist.

    Existence is read from ``PRAGMA table_info`` rather than inferred from SQLite's
    "duplicate column" error text, so a real ALTER failure always surfaces (#679).
    """
    existing = {row[1] for row in cursor.execute(f"PRAGMA table_info({table})")}  # noqa: S608
    for col_name, col_def in columns:
        if col_name not in existing:
            cursor.execute(f"ALTER TABLE {table} ADD COLUMN {col_name} {col_def}")


@_rollback_on_error
def save_paper(
    conn: sqlite3.Connection,
    file_name: str,
    file_hash: str,
    **kwargs,
) -> int:
    """Save paper to database and return paper_id.

    Args:
        conn: Database connection.
        file_name: Name of the PDF file.
        file_hash: Hash of the file content.
        **kwargs: Optional metadata: title, authors (list), year, pages,
                  categories (list), published_date (str), source (str),
                  arxiv_id (str).

    Returns:
        The paper_id of the saved paper.
    """
    cursor = conn.cursor()
    ingested_at = datetime.now(UTC).isoformat()

    authors = kwargs.get("authors")
    # ensure_ascii=False keeps non-ASCII names readable in the column (#933).
    authors_json = json.dumps(authors, ensure_ascii=False) if authors else None

    categories = kwargs.get("categories")
    categories_json = json.dumps(categories, ensure_ascii=False) if categories else None

    cursor.execute(
        """
        INSERT INTO papers
            (file_name, file_hash, title, authors, year, pages, ingested_at, status,
             categories, published_date, source, arxiv_id)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """,
        (
            file_name,
            file_hash,
            kwargs.get("title"),
            authors_json,
            kwargs.get("year"),
            kwargs.get("pages"),
            ingested_at,
            "pending",
            categories_json,
            kwargs.get("published_date"),
            kwargs.get("source"),
            kwargs.get("arxiv_id") or arxiv_id_from_file_name(file_name),
        ),
    )
    conn.commit()
    return cursor.lastrowid


@_rollback_on_error
def update_paper_status(conn: sqlite3.Connection, paper_id: int, status: str, *, commit: bool = True) -> None:
    """Update paper status. commit=False leaves the transaction open for the caller to commit (#927)."""
    cursor = conn.cursor()
    cursor.execute("UPDATE papers SET status = ? WHERE id = ?", (status, paper_id))
    if commit:
        conn.commit()


def delete_paper(conn: sqlite3.Connection, paper_id: int) -> None:
    """Delete a paper and its chunks/summary by id (#145).

    chunks_fts is an FTS5 external-content table (content='chunks').  SQLite
    does NOT auto-update FTS indexes when the content table changes, so we
    must delete the FTS rows explicitly before removing the chunks rows (#188).
    """
    cursor = conn.cursor()
    cursor.execute(
        "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE paper_id = ?)",
        (paper_id,),
    )
    cursor.execute("DELETE FROM chunks WHERE paper_id = ?", (paper_id,))
    cursor.execute("DELETE FROM summaries WHERE paper_id = ?", (paper_id,))
    cursor.execute("DELETE FROM papers WHERE id = ?", (paper_id,))
    conn.commit()


def update_paper_score(conn: sqlite3.Connection, paper_id: int, score: float) -> None:
    """Update computed relevance score for a paper."""
    cursor = conn.cursor()
    cursor.execute("UPDATE papers SET score = ? WHERE id = ?", (score, paper_id))
    conn.commit()


@_rollback_on_error
def save_chunks(conn: sqlite3.Connection, paper_id: int, chunks: list[dict], *, commit: bool = True) -> None:
    """Save chunks to database and FTS5 index. commit=False leaves the transaction open (#927)."""
    cursor = conn.cursor()
    for chunk in chunks:
        cursor.execute(
            """
            INSERT INTO chunks (paper_id, chunk_index, page_start, page_end, text, token_count, qdrant_id)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
            (
                paper_id,
                chunk["chunk_index"],
                chunk["page_start"],
                chunk["page_end"],
                chunk["text"],
                chunk["token_count"],
                chunk["qdrant_id"],
            ),
        )
        chunk_id = cursor.lastrowid
        cursor.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (chunk_id, chunk["text"]))
    if commit:
        conn.commit()


def _safe_json_loads(raw, column: str, row_id, default=None):
    """json.loads ``raw``; on a corrupt value log column + row id (never the value) and return ``default``.

    One hand-edited or partially written row must not fail a whole listing or server startup (#931).
    """
    try:
        return json.loads(raw)
    except (ValueError, TypeError) as e:
        logger.warning("Corrupt JSON in column %s (row id %s): %s; using default", column, row_id, type(e).__name__)
        return default


# Fallback for a corrupt JSON column; columns not listed fall back to None.
_JSON_DEFAULTS = {"keywords": [], "errors": []}


def _decode_json_fields(row, fields: tuple[str, ...], row_id=None) -> dict:
    """Convert a row to a dict, json.loads-ing the given non-empty fields.

    A corrupt field is logged and replaced by its default instead of raising (#931).
    ``row_id`` is only used in the log message; it falls back to the row's ``id``/``paper_id``.
    """
    d = dict(row)
    if row_id is None:
        row_id = d.get("id", d.get("paper_id"))
    for field in fields:
        if d.get(field):
            d[field] = _safe_json_loads(d[field], field, row_id, _JSON_DEFAULTS.get(field))
    return d


def _deserialize_paper(row) -> dict:
    """Convert a papers row to a dict, deserializing JSON list fields."""
    return _decode_json_fields(row, ("authors", "categories"))


def list_papers_filtered(
    conn: sqlite3.Connection,
    limit: int = 20,
    offset: int = 0,
    author: str | None = None,
    category: str | None = None,
    sort: str = "ingested_at",
) -> tuple[int, list[dict]]:
    """List papers with optional author/category filters, pagination, and sort.

    Args:
        conn: Database connection.
        limit: Maximum rows to return.
        offset: Rows to skip.
        author: Substring to match against the authors JSON column.
        category: Exact category code that must appear in the categories JSON array.
        sort: Sort field — 'ingested_at' (default) or 'score' (highest first,
              unscored papers last).

    Returns:
        (total, papers) where total is the number of papers matching the
        filters (before limit/offset), not the count of all papers.
    """
    cursor = conn.cursor()
    conditions: list[str] = []
    params: list = []

    if author:
        # Match per decoded name via json_each, so rows stored with \uXXXX escapes (written before
        # #933) and rows stored as UTF-8 both match, and JSON syntax characters never do.
        # Escape LIKE wildcards so '%' / '_' in user input match literally.
        escaped = author.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        conditions.append("EXISTS (SELECT 1 FROM json_each(papers.authors) WHERE value LIKE ? ESCAPE '\\')")
        params.append(f"%{escaped}%")
    if category:
        # categories is a JSON array; LIKE '%cs.AI%' would also match "cs.AIS" or "stat.AI".
        conditions.append("EXISTS (SELECT 1 FROM json_each(papers.categories) WHERE value = ?)")
        params.append(category)

    where = f"WHERE {' AND '.join(conditions)}" if conditions else ""

    # Unique tiebreak (id) keeps LIMIT/OFFSET pages disjoint when the sort key ties (#826).
    order_by = ("COALESCE(score, -1) DESC" if sort == "score" else "ingested_at DESC") + ", id DESC"

    # COUNT and the paginated SELECT must see the same snapshot, or a
    # concurrent writer committing between the two queries can make `total`
    # disagree with the rows actually returned across a page walk.
    with _read_snapshot(conn, "list_papers_filtered"):
        cursor.execute(f"SELECT COUNT(*) FROM papers {where}", params)
        total = cursor.fetchone()[0]

        cursor.execute(
            f"SELECT * FROM papers {where} ORDER BY {order_by} LIMIT ? OFFSET ?",
            params + [limit, offset],
        )
        papers = [_deserialize_paper(row) for row in cursor.fetchall()]

    return total, papers


def get_all_papers_for_scoring(conn: sqlite3.Connection) -> list[dict]:
    """Fetch minimal paper data needed for score computation."""
    cursor = conn.cursor()
    cursor.execute("SELECT id, categories, published_date FROM papers")
    return [_decode_json_fields(row, ("categories",)) for row in cursor.fetchall()]


def list_paper_ids_by_status(conn: sqlite3.Connection, status: str) -> list[int]:
    """Return IDs of all papers with the given status."""
    cursor = conn.cursor()
    cursor.execute("SELECT id FROM papers WHERE status = ?", (status,))
    return [row[0] for row in cursor.fetchall()]


def get_paper_by_hash(conn: sqlite3.Connection, file_hash: str) -> dict | None:
    """Return ``{"id", "status"}`` of the paper with this file_hash, or None."""
    cursor = conn.cursor()
    cursor.execute("SELECT id, status FROM papers WHERE file_hash = ?", (file_hash,))
    row = cursor.fetchone()
    return {"id": row["id"], "status": row["status"]} if row is not None else None


def count_rows(conn: sqlite3.Connection) -> dict[str, int]:
    """Return row counts of the papers and chunks tables."""
    papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    return {"papers": papers, "chunks": chunks}


def get_paper(conn: sqlite3.Connection, paper_id: int) -> dict | None:
    """Get a specific paper by ID."""
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM papers WHERE id = ?", (paper_id,))
    row = cursor.fetchone()
    return _deserialize_paper(row) if row is not None else None


def get_chunks(conn: sqlite3.Connection, paper_id: int) -> list[dict]:
    """Get all chunks for a paper."""
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM chunks WHERE paper_id = ? ORDER BY chunk_index", (paper_id,))
    return [dict(row) for row in cursor.fetchall()]


def escape_fts5_query(query: str) -> str:
    """Quote each whitespace-separated token as an FTS5 string literal.

    Wrapping every token in double quotes (with any internal ``"`` doubled)
    makes FTS5 treat it as a literal term, so user input can't inject
    operators (AND/OR/NEAR/``*``, ``column:`` filters) or trigger fts5 syntax
    errors via unbalanced quotes. Multi-word input keeps its implicit-AND
    semantics. Returns ``'""'`` (matches nothing) for blank input.

    NUL is treated as whitespace: FTS5 reads the MATCH expression as a C string,
    so a NUL inside a quoted token ends the expression there and SQLite raises
    ``unterminated string``.
    """
    tokens = query.replace("\x00", " ").split()
    if not tokens:
        return '""'
    return " ".join('"' + token.replace('"', '""') + '"' for token in tokens)


def search_fts(
    conn: sqlite3.Connection,
    query: str,
    limit: int = 10,
    paper_id: int | None = None,
) -> list[dict]:
    """Search chunks using FTS5 with BM25 ranking.

    The query is escaped via :func:`escape_fts5_query` before being passed to
    ``MATCH`` so arbitrary user input is treated as literal terms.

    Only chunks of ``indexed`` papers are returned: a failed / pending paper can
    still own chunks (partial ingest) and must not surface, matching the vector
    side which drops its Qdrant points (#926).
    """
    match_query = escape_fts5_query(query)
    conditions: list[str] = ["chunks_fts MATCH ?", "p.status = 'indexed'"]
    params: list = [match_query]
    if paper_id is not None:
        conditions.append("c.paper_id = ?")
        params.append(paper_id)
    params.append(limit)
    cursor = conn.cursor()
    cursor.execute(
        f"""
        SELECT c.id as chunk_id, c.paper_id, c.chunk_index, c.page_start, c.text, bm25(chunks_fts) as rank
        FROM chunks_fts
        JOIN chunks c ON chunks_fts.rowid = c.id
        JOIN papers p ON p.id = c.paper_id
        WHERE {" AND ".join(conditions)}
        ORDER BY rank
        LIMIT ?
        """,
        params,
    )
    return [dict(row) for row in cursor.fetchall()]


def get_summary(conn: sqlite3.Connection, paper_id: int) -> dict | None:
    """Get cached summary for a paper."""
    cursor = conn.cursor()
    cursor.execute(
        f"""
        SELECT model, {", ".join(SUMMARY_COLUMNS)}
        FROM summaries WHERE paper_id = ?
    """,
        (paper_id,),
    )
    row = cursor.fetchone()
    if row is None:
        return None
    return _decode_json_fields(row, ("keywords", "raw_json"), row_id=paper_id)


def list_summaries(
    conn: sqlite3.Connection,
    limit: int = 20,
    offset: int = 0,
) -> tuple[int, list[dict]]:
    """List all summaries joined with paper info.

    Args:
        conn: Database connection.
        limit: Maximum rows to return.
        offset: Rows to skip.

    Returns:
        (total, summaries) where total is the count of all summaries.
    """
    cursor = conn.cursor()
    # COUNT and the SELECT must see one snapshot (#1035), as in list_papers_filtered.
    with _read_snapshot(conn, "list_summaries"):
        cursor.execute("SELECT COUNT(*) FROM summaries")
        total = cursor.fetchone()[0]

        summary_select = ", ".join(f"s.{c}" for c in (*SUMMARY_FIELDS, "created_at"))
        cursor.execute(
            f"""
            SELECT
                s.paper_id,
                s.model,
                {summary_select},
                p.file_name,
                p.title,
                p.authors,
                p.categories,
                p.published_date,
                p.source
            FROM summaries s
            JOIN papers p ON s.paper_id = p.id
            ORDER BY s.created_at DESC, s.paper_id DESC
            LIMIT ? OFFSET ?
        """,
            (limit, offset),
        )

        items = [_decode_json_fields(row, ("keywords", "authors", "categories")) for row in cursor.fetchall()]

    return total, items


@_rollback_on_error
def save_summary(conn: sqlite3.Connection, paper_id: int, model: str, summary: dict) -> None:
    """Save or update summary for a paper (upsert)."""
    cursor = conn.cursor()
    created_at = datetime.now(UTC).isoformat()
    keywords_json = json.dumps(summary.get("keywords", []))
    raw_json = json.dumps(summary)
    columns = ("paper_id", "model", *SUMMARY_FIELDS, "raw_json", "created_at")
    updates = ",\n            ".join(f"{c} = excluded.{c}" for c in columns if c != "paper_id")
    values = {f: summary.get(f, "") for f in SUMMARY_TEXT_FIELDS}
    values["keywords"] = keywords_json
    cursor.execute(
        f"""
        INSERT INTO summaries ({", ".join(columns)})
        VALUES ({", ".join("?" * len(columns))})
        ON CONFLICT(paper_id) DO UPDATE SET
            {updates}
    """,
        (
            paper_id,
            model,
            *(values[f] for f in SUMMARY_FIELDS),
            raw_json,
            created_at,
        ),
    )
    conn.commit()


@_rollback_on_error
def upsert_job(conn: sqlite3.Connection, job) -> None:
    """Insert or update a job row from a ``jobs.Job`` dataclass instance.

    The column list comes from the dataclass fields, so adding a Job field needs no change
    here (the DB column is the only other place). ``errors``/``result`` are stored as JSON.
    ``started_at`` is set on insert and never updated, as before.
    """
    names = [f.name for f in dataclasses.fields(job)]
    values = [getattr(job, n) for n in names]
    for i, n in enumerate(names):
        if n == "errors":
            values[i] = json.dumps(values[i])
        elif n == "result":
            values[i] = json.dumps(values[i]) if values[i] is not None else None
    updates = ", ".join(f"{n} = excluded.{n}" for n in names if n not in ("id", "started_at"))
    conn.execute(
        f"INSERT INTO jobs ({', '.join(names)}) VALUES ({', '.join('?' * len(names))}) "  # noqa: S608
        f"ON CONFLICT(id) DO UPDATE SET {updates}",
        values,
    )
    conn.commit()


def _job_row(row: sqlite3.Row) -> dict:
    """Decode a jobs row. Corrupt errors/result JSON falls back to []/None so startup survives (#931)."""
    d = dict(row)
    d["errors"] = _safe_json_loads(d["errors"], "errors", d.get("id"), [])
    d["result"] = _safe_json_loads(d["result"], "result", d.get("id")) if d.get("result") else None
    return d


def load_job(conn: sqlite3.Connection, job_id: str) -> dict | None:
    """Load one job row by ID, or None if absent (#774: evicted jobs stay in SQLite)."""
    row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
    if row is None:
        return None
    return _job_row(row)


def load_all_jobs(conn: sqlite3.Connection) -> list[dict]:
    """Load all job rows ordered by start time (oldest first)."""
    return [_job_row(row) for row in conn.execute("SELECT * FROM jobs ORDER BY started_at ASC").fetchall()]


def load_startup_jobs(conn: sqlite3.Connection, finished_cap: int) -> list[dict]:
    """Load the jobs JobStore.init() needs: every pending/running row plus the newest ``finished_cap`` others.

    Bounds startup time/memory by ``finished_cap`` instead of the lifetime job count (#1056).
    In-flight rows are selected by ``status`` alone, so one that still has ``finished_at`` set
    (a cancelled summarize-all) is always returned and reconciled. Oldest started first.
    """
    in_flight = conn.execute(
        "SELECT * FROM jobs WHERE status IN ('pending', 'running') ORDER BY started_at ASC"
    ).fetchall()
    finished = conn.execute(
        "SELECT * FROM jobs WHERE status NOT IN ('pending', 'running') ORDER BY finished_at DESC, id DESC LIMIT ?",
        (max(finished_cap, 0),),
    ).fetchall()
    return sorted((_job_row(r) for r in (*in_flight, *finished)), key=lambda d: d["started_at"])

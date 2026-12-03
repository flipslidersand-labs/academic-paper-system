#!/usr/bin/env python3
"""PubMed Central paper collector.

Searches PubMed Central (PMC) for open-access papers and ingests their PDFs
into the academic-paper-system API via the NCBI E-utilities API.

Usage:
    python scripts/pubmed_collect.py
    python scripts/pubmed_collect.py --terms "machine learning" --max 5
    python scripts/pubmed_collect.py --api-key YOUR_NCBI_KEY

Exit codes:
    0 — all papers processed (new + duplicate)
    1 — one or more papers failed
"""

import argparse
import os
import sys
import time
from datetime import date

import defusedxml.ElementTree as ET  # noqa: N817 (matches stdlib ET convention)
import httpx
from _collect_common import add_common_args, ingest_downloaded, run_collect, write_summary
from cli_utils import check_date_order, positive_int

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
PMC_PDF_URL = "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/pdf/"


class EsearchError(RuntimeError):
    """esearch answered HTTP 200 but with an error body (#854)."""


def _safe_error(exc: Exception) -> str:
    """Describe an error without leaking the api_key query parameter.

    httpx.HTTPStatusError's str() embeds the full request URL (including
    ?api_key=...), so report only status code + endpoint path (#479).
    """
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code} from {exc.request.url.path}"
    if isinstance(exc, httpx.RequestError):
        return f"{type(exc).__name__} requesting {exc.request.url.path}"
    return type(exc).__name__


def fetch_pmc_ids(
    terms: list[str],
    max_results: int,
    *,
    client: httpx.Client,
    api_key: str = "",
    timeout: int = 30,
    from_date: str = "",
    until_date: str = "",
) -> list[str]:
    """Search PMC for open-access paper IDs."""
    query = " OR ".join(f'"{t}"' for t in terms) + " AND open access[filter]"
    params: dict = {
        "db": "pmc",
        "term": query,
        "retmax": max_results,
        "sort": "pub date",
        "retmode": "json",
    }
    if api_key:
        params["api_key"] = api_key
    if from_date or until_date:
        # esearch ignores mindate/maxdate unless both are sent (#823), so fill the
        # missing side with an open bound.
        params["datetype"] = "pdat"
        params["mindate"] = from_date or "1800-01-01"
        params["maxdate"] = until_date or "2099-12-31"

    resp = client.get(ESEARCH_URL, params=params, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    if not isinstance(data, dict):
        raise EsearchError("esearch returned a non-object response")
    result = data.get("esearchresult")
    if not isinstance(result, dict):
        result = {}
    # NCBI may return an error body with HTTP 200; do not treat it as an empty result (#854).
    # Keep the message free of the request URL so api_key never leaks.
    if data.get("error"):
        # The top-level error response may carry an "api-key" field, so never echo it.
        raise EsearchError("esearch returned an error response")
    if result.get("ERROR"):
        raise EsearchError(f"esearch returned an error: {str(result['ERROR'])[:200]}")
    # errorlist/warninglist (e.g. phrasesnotfound) accompany successful searches; warn only.
    for key in ("errorlist", "warninglist"):
        if result.get(key) and any(result[key].values() if isinstance(result[key], dict) else [1]):
            print(f"[pubmed] WARNING: esearch {key}: {result[key]}", file=sys.stderr)
    return result.get("idlist", [])


def fetch_paper_metadata(
    pmc_ids: list[str],
    *,
    client: httpx.Client,
    api_key: str = "",
    timeout: int = 60,
) -> list[dict]:
    """Fetch XML metadata for a batch of PMC IDs."""
    if not pmc_ids:
        return []
    params: dict = {
        "db": "pmc",
        "id": ",".join(pmc_ids),
        "rettype": "xml",
        "retmode": "xml",
    }
    if api_key:
        params["api_key"] = api_key

    resp = client.get(EFETCH_URL, params=params, timeout=timeout)
    resp.raise_for_status()

    # ParseError propagates so main() records fetch_error and exits 1 instead of
    # silently ingesting 0 papers (#721).
    root = ET.fromstring(resp.content)
    papers: list[dict] = []
    for article in root.findall(".//article"):
        meta = _parse_article(article)
        if meta:
            papers.append(meta)
    return papers


def _build_pub_date(elem) -> str | None:
    """Build an ISO date from a PMC <pub-date>, or None if unusable (#821).

    month/day may be missing, empty, non-numeric ('Jan'), or out of range. Fall
    back y-m-d -> y-m-1 -> y-1-1 -> None so /papers/ingest never gets a 422 for
    metadata alone. Future dates (the server rejects them) and years before
    1900 become None.
    """

    def num(tag: str) -> int | None:
        text = (elem.findtext(tag) or "").strip()
        return int(text) if text.isascii() and text.isdigit() else None

    year_text = (elem.findtext("year") or "").strip()
    if not (year_text.isascii() and year_text.isdigit()):
        return None
    year = int(year_text)
    month = num("month")
    # A day without a usable month is meaningless, so it falls through to year-only.
    candidates = [(month, num("day") or 1), (month, 1)] if month else []
    for month, day in [*candidates, (1, 1)]:
        try:
            parsed = date(year, month, day)
        except ValueError:
            continue
        if parsed > date.today() or year < 1900:
            return None
        return parsed.isoformat()
    return None


def _parse_article(article) -> dict | None:
    """Extract metadata from a PMC article XML element."""
    pmc_elem = article.find(".//article-id[@pub-id-type='pmc']")
    if pmc_elem is None or not pmc_elem.text:
        return None
    pmc_id = pmc_elem.text.strip()

    title_elem = article.find(".//article-title")
    title = "".join(title_elem.itertext()) if title_elem is not None else ""
    title = title.replace("\n", " ").strip()

    authors: list[str] = []
    for contrib in article.findall(".//contrib[@contrib-type='author']"):
        surname = contrib.findtext("name/surname", "")
        given = contrib.findtext("name/given-names", "")
        name = f"{given} {surname}".strip()
        if name:
            authors.append(name)

    # Prefer epub date, fall back to any pub-date. Element truthiness is
    # deprecated (childless elements are falsy), so compare against None.
    pub_date_elem = next(
        (
            elem
            for elem in (
                article.find(".//pub-date[@pub-type='epub']"),
                article.find(".//pub-date[@date-type='pub']"),
                article.find(".//pub-date"),
            )
            if elem is not None
        ),
        None,
    )
    pub_date = _build_pub_date(pub_date_elem) if pub_date_elem is not None else None

    categories: list[str] = []
    for subj in article.findall(".//subject"):
        text = (subj.text or "").strip()
        if text:
            categories.append(text)

    return {
        "pmc_id": pmc_id,
        "title": title,
        "authors": authors,
        "pub_date": pub_date,
        "categories": categories,
    }


def ingest_paper(
    client: httpx.Client,
    paper: dict,
    api_url: str,
    pdf_timeout: int = 60,
    poll_timeout: int = 300,
) -> dict:
    """Stream the PDF from PMC and submit it via the ingest API."""
    pmc_id = paper["pmc_id"]
    pdf_url = PMC_PDF_URL.format(pmc_id=pmc_id)
    result = ingest_downloaded(
        client,
        api_url,
        pdf_url=pdf_url,
        file_name=f"pmc_{pmc_id}.pdf",
        title=paper["title"],
        authors=paper["authors"],
        categories=paper["categories"],
        published_date=paper["pub_date"],
        source="pubmed",
        pdf_timeout=pdf_timeout,
        poll_timeout=poll_timeout,
    )
    return {**result, "label": f"PMC{pmc_id}", "pmc_id": pmc_id}


def main() -> None:
    parser = argparse.ArgumentParser(description="PubMed Central paper collector")
    parser.add_argument(
        "--terms",
        nargs="+",
        default=["artificial intelligence", "machine learning"],
        help="Search terms (default: artificial intelligence, machine learning)",
    )
    parser.add_argument(
        "--max",
        type=positive_int,
        default=5,
        dest="max_results",
        help="Max papers to ingest (default: 5)",
    )
    parser.add_argument(
        "--api-key",
        default="",
        help="NCBI API key (optional; prefer env NCBI_API_KEY — argv is visible in ps)",
    )
    add_common_args(parser)
    args = parser.parse_args()
    check_date_order(parser, args.from_date, args.until_date)
    api_key = args.api_key or os.environ.get("NCBI_API_KEY", "")

    print(f"[pubmed] terms={args.terms} max={args.max_results} api={args.api_url}")

    # Use a single shared Client for the entire run (fetch + ingest) so TCP
    # connections to NCBI and the ingest API are reused (#192).
    with httpx.Client() as shared_client:
        try:
            pmc_ids = fetch_pmc_ids(
                args.terms,
                args.max_results,
                client=shared_client,
                api_key=api_key,
                from_date=args.from_date,
                until_date=args.until_date,
            )
        except Exception as exc:
            err = str(exc) if isinstance(exc, EsearchError) else _safe_error(exc)
            print(f"[pubmed] ERROR fetching PMC IDs: {err}", file=sys.stderr)
            if isinstance(exc, EsearchError):
                # Other fetch failures keep the no-summary behavior pending #528.
                write_summary(args.summary_file, fetched=0, fetch_error=err)
            sys.exit(1)

        print(f"[pubmed] found {len(pmc_ids)} PMC IDs")
        if not pmc_ids:
            write_summary(args.summary_file, fetched=0)
            sys.exit(0)

        time.sleep(0.34)  # respect 3 req/sec default rate limit
        try:
            papers = fetch_paper_metadata(pmc_ids, client=shared_client, api_key=api_key)
        except Exception as exc:
            err = _safe_error(exc)
            print(f"[pubmed] ERROR fetching metadata: {err}", file=sys.stderr)
            write_summary(args.summary_file, fetched=0, fetch_error=err)
            sys.exit(1)

        print(f"[pubmed] parsed {len(papers)} articles")
        fetch_error: str | None = None
        if len(papers) < len(pmc_ids):
            fetch_error = f"parsed {len(papers)} of {len(pmc_ids)} requested articles"
            print(f"[pubmed] WARNING: {fetch_error}", file=sys.stderr)
            if not papers:
                write_summary(args.summary_file, fetched=0, fetch_error=fetch_error)
                sys.exit(1)

        def _ingest(client, paper):
            time.sleep(0.34)  # respect PMC rate limit (3 req/sec default)
            return ingest_paper(client, paper, args.api_url, poll_timeout=args.poll_timeout)

        run_collect("PubMed", papers, _ingest, args.summary_file, fetch_error=fetch_error, label_keys=("pmc_id",))


if __name__ == "__main__":
    main()

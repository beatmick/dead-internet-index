"""Fetch arXiv paper metadata and abstracts via the arXiv Atom API.

Fetches month-by-month for requested categories, filters to primary-category
papers only, checkpoints each month to Parquet, and merges into a deduplicated
dataset sorted by submission date.
"""

from __future__ import annotations

import argparse
import calendar
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import httpx
import polars as pl

ARXIV_API_URL = "https://export.arxiv.org/api/query"
USER_AGENT = (
    "dead-internet-index/0.1.0 "
    "(arXiv abstract fetcher; mailto:mikailcakmak2323@gmail.com)"
)

ATOM_NS = "http://www.w3.org/2005/Atom"
ARXIV_NS = "http://arxiv.org/schemas/atom"
OPENSEARCH_NS = "http://a9.com/-/spec/opensearch/1.1/"

DEFAULT_START = "2019-01"
DEFAULT_END = "2026-11"
DEFAULT_CATEGORIES = ["cs.CL", "math.NT"]
SMOKE_TEST_MONTHS = [(2020, 1), (2025, 1)]

PAGE_SIZE = 500
MIN_REQUEST_INTERVAL_SECONDS = 3.0
MAX_RETRIES = 6
INITIAL_BACKOFF_SECONDS = 5.0
MAX_BACKOFF_SECONDS = 120.0
EMPTY_PAGE_RETRIES = 3

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MONTHLY_DIR = PROJECT_ROOT / "data" / "raw" / "arxiv_monthly"
MAIN_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "arxiv_cs_cl_math_nt.parquet"
SMOKE_TEST_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "arxiv_smoke_test.parquet"

SCHEMA: dict[str, pl.DataType] = {
    "arxiv_id": pl.String,
    "primary_category": pl.String,
    "categories": pl.String,
    "submitted_date": pl.Datetime("us", "UTC"),
    "year_month": pl.String,
    "title": pl.String,
    "abstract": pl.String,
    "word_count": pl.Int64,
}

_VERSION_SUFFIX_RE = re.compile(r"v\d+$")
_YEAR_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")


class ArxivAPIError(RuntimeError):
    """Raised when the arXiv API returns an error feed or unrecoverable failure."""


def parse_year_month(value: str) -> tuple[int, int]:
    """Parse a YYYY-MM string into (year, month)."""
    match = _YEAR_MONTH_RE.match(value.strip())
    if not match:
        raise ValueError(f"Invalid YYYY-MM value: {value!r}")
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        raise ValueError(f"Month must be between 01 and 12, got: {value!r}")
    return year, month


def iter_months(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    """Return an inclusive list of (year, month) tuples from start to end."""
    if start > end:
        raise ValueError(
            f"Start month {start[0]:04d}-{start[1]:02d} is after "
            f"end month {end[0]:04d}-{end[1]:02d}."
        )
    months: list[tuple[int, int]] = []
    year, month = start
    while (year, month) <= end:
        months.append((year, month))
        if month == 12:
            year += 1
            month = 1
        else:
            month += 1
    return months


def collapse_whitespace(text: str | None) -> str:
    """Collapse all runs of whitespace/newlines into single spaces."""
    if not text:
        return ""
    return " ".join(text.split())


def extract_base_arxiv_id(raw_id: str) -> str:
    """Extract the base arXiv ID with any version suffix (e.g. v1) stripped."""
    cleaned = raw_id.strip()
    if "/abs/" in cleaned:
        cleaned = cleaned.split("/abs/", 1)[1]
    return _VERSION_SUFFIX_RE.sub("", cleaned)


def build_month_query(category: str, year: int, month: int) -> str:
    """Build the arXiv search_query for a single category and calendar month."""
    last_day = calendar.monthrange(year, month)[1]
    start_ts = f"{year:04d}{month:02d}010000"
    end_ts = f"{year:04d}{month:02d}{last_day:02d}2359"
    return f"cat:{category} AND submittedDate:[{start_ts} TO {end_ts}]"


def monthly_checkpoint_path(
    category: str, year: int, month: int, monthly_dir: Path = MONTHLY_DIR
) -> Path:
    """Return the parquet checkpoint path for a (category, year, month) slice."""
    return monthly_dir / f"{category}_{year:04d}_{month:02d}.parquet"


def parse_atom_feed(
    xml_text: str, requested_category: str
) -> tuple[list[dict[str, object]], int, int | None]:
    """Parse an arXiv Atom XML response.

    Returns:
        (kept_records, total_entries_in_page, opensearch_total_results)
    """
    root = ET.fromstring(xml_text)

    total_results_el = root.find(f"{{{OPENSEARCH_NS}}}totalResults")
    total_results: int | None = None
    if total_results_el is not None and total_results_el.text:
        try:
            total_results = int(total_results_el.text.strip())
        except ValueError:
            total_results = None

    entries = root.findall(f"{{{ATOM_NS}}}entry")
    kept: list[dict[str, object]] = []

    for entry in entries:
        id_el = entry.find(f"{{{ATOM_NS}}}id")
        raw_id = (id_el.text or "").strip() if id_el is not None else ""
        if "arxiv.org/api/errors" in raw_id:
            summary_el = entry.find(f"{{{ATOM_NS}}}summary")
            err_msg = collapse_whitespace(
                summary_el.text if summary_el is not None else raw_id
            )
            raise ArxivAPIError(f"arXiv API returned error entry: {err_msg}")

        primary_el = entry.find(f"{{{ARXIV_NS}}}primary_category")
        primary_category = (
            primary_el.attrib.get("term", "").strip()
            if primary_el is not None
            else ""
        )
        if primary_category != requested_category:
            continue

        published_el = entry.find(f"{{{ATOM_NS}}}published")
        if published_el is None or not published_el.text:
            continue
        submitted_date = datetime.fromisoformat(
            published_el.text.strip().replace("Z", "+00:00")
        ).astimezone(timezone.utc)

        category_terms = [
            cat_el.attrib["term"].strip()
            for cat_el in entry.findall(f"{{{ATOM_NS}}}category")
            if cat_el.attrib.get("term", "").strip()
        ]
        categories = " ".join(category_terms)

        title_el = entry.find(f"{{{ATOM_NS}}}title")
        summary_el = entry.find(f"{{{ATOM_NS}}}summary")
        title = collapse_whitespace(title_el.text if title_el is not None else "")
        abstract = collapse_whitespace(
            summary_el.text if summary_el is not None else ""
        )
        word_count = len(abstract.split()) if abstract else 0

        kept.append(
            {
                "arxiv_id": extract_base_arxiv_id(raw_id),
                "primary_category": primary_category,
                "categories": categories,
                "submitted_date": submitted_date,
                "year_month": submitted_date.strftime("%Y-%m"),
                "title": title,
                "abstract": abstract,
                "word_count": word_count,
            }
        )

    return kept, len(entries), total_results


class ArxivClient:
    """Rate-limited HTTP client for the arXiv Atom API with exponential backoff."""

    def __init__(
        self,
        min_interval: float = MIN_REQUEST_INTERVAL_SECONDS,
        max_retries: int = MAX_RETRIES,
        initial_backoff: float = INITIAL_BACKOFF_SECONDS,
        max_backoff: float = MAX_BACKOFF_SECONDS,
    ) -> None:
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.initial_backoff = initial_backoff
        self.max_backoff = max_backoff
        self._last_request_at: float | None = None
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=httpx.Timeout(connect=15.0, read=60.0, write=15.0, pool=15.0),
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> ArxivClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _wait_for_rate_limit(self) -> None:
        if self._last_request_at is None:
            return
        elapsed = time.monotonic() - self._last_request_at
        remaining = self.min_interval - elapsed
        if remaining > 0:
            time.sleep(remaining)

    def _compute_backoff(self, attempt: int, retry_after: str | None = None) -> float:
        backoff = min(self.initial_backoff * (2**attempt), self.max_backoff)
        if retry_after:
            try:
                backoff = max(backoff, float(retry_after))
            except ValueError:
                pass
        return max(backoff, self.min_interval)

    def fetch_page(
        self, search_query: str, start: int, max_results: int = PAGE_SIZE
    ) -> str:
        """Fetch one Atom XML page with rate limiting and exponential backoff."""
        params = {
            "search_query": search_query,
            "start": str(start),
            "max_results": str(max_results),
            "sortBy": "submittedDate",
            "sortOrder": "ascending",
        }

        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_limit()
            try:
                response = self._client.get(ARXIV_API_URL, params=params)
                self._last_request_at = time.monotonic()
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                self._last_request_at = time.monotonic()
                last_error = exc
                if attempt >= self.max_retries:
                    break
                delay = self._compute_backoff(attempt)
                print(
                    f"  [retry {attempt + 1}/{self.max_retries}] "
                    f"network/timeout error ({exc}); sleeping {delay:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
                continue

            status = response.status_code
            if status == 200:
                return response.text

            if status == 429 or 500 <= status < 600:
                last_error = httpx.HTTPStatusError(
                    f"HTTP {status}", request=response.request, response=response
                )
                if attempt >= self.max_retries:
                    break
                delay = self._compute_backoff(
                    attempt, response.headers.get("Retry-After")
                )
                print(
                    f"  [retry {attempt + 1}/{self.max_retries}] "
                    f"HTTP {status}; sleeping {delay:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
                continue

            response.raise_for_status()

        raise ArxivAPIError(
            f"Failed after {self.max_retries + 1} attempts for query "
            f"{search_query!r} (start={start}): {last_error}"
        )


def fetch_month(
    client: ArxivClient,
    category: str,
    year: int,
    month: int,
    page_size: int = PAGE_SIZE,
) -> tuple[pl.DataFrame, int]:
    """Fetch all entries for a single (category, year, month) slice.

    Returns:
        (dataframe_of_primary_category_papers, total_fetched_entries)
    """
    query = build_month_query(category, year, month)
    start = 0
    total_fetched = 0
    kept_records: list[dict[str, object]] = []
    empty_retries = 0

    while True:
        xml_text = client.fetch_page(query, start=start, max_results=page_size)
        try:
            page_kept, page_count, total_results = parse_atom_feed(xml_text, category)
        except (ET.ParseError, ArxivAPIError) as exc:
            empty_retries += 1
            if empty_retries <= EMPTY_PAGE_RETRIES:
                delay = min(
                    INITIAL_BACKOFF_SECONDS * (2 ** (empty_retries - 1)),
                    MAX_BACKOFF_SECONDS,
                )
                print(
                    f"  [retry {empty_retries}/{EMPTY_PAGE_RETRIES}] "
                    f"parse/API error ({exc}); sleeping {delay:.1f}s...",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(delay)
                continue
            raise

        if page_count == 0:
            if total_results is not None and start < total_results:
                empty_retries += 1
                if empty_retries <= EMPTY_PAGE_RETRIES:
                    delay = min(
                        INITIAL_BACKOFF_SECONDS * (2 ** (empty_retries - 1)),
                        MAX_BACKOFF_SECONDS,
                    )
                    print(
                        f"  [retry {empty_retries}/{EMPTY_PAGE_RETRIES}] "
                        f"empty page at start={start}/{total_results}; "
                        f"sleeping {delay:.1f}s...",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(delay)
                    continue
                print(
                    f"  [warn] stopping early for {category} {year:04d}-{month:02d} "
                    f"at start={start}/{total_results} after repeated empty pages.",
                    file=sys.stderr,
                    flush=True,
                )
            break

        empty_retries = 0
        kept_records.extend(page_kept)
        total_fetched += page_count
        start += page_count

        if total_results is not None and start >= total_results:
            break
        if page_count < page_size:
            break

    df = pl.DataFrame(kept_records, schema=SCHEMA)
    return df, total_fetched


def write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    """Write a Polars DataFrame to Parquet atomically via a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    try:
        df.write_parquet(tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def merge_monthly_files(
    parquet_paths: Iterable[Path], output_path: Path
) -> tuple[int, int]:
    """Merge monthly Parquet files, deduplicate by arxiv_id (earliest date), sort, save.

    Returns:
        (unique_row_count, duplicates_removed)
    """
    frames: list[pl.DataFrame] = []
    for path in parquet_paths:
        if path.exists():
            frames.append(pl.read_parquet(path))

    if not frames:
        merged = pl.DataFrame(schema=SCHEMA)
        write_parquet_atomic(merged, output_path)
        return 0, 0

    combined = pl.concat(frames, how="vertical")
    raw_count = combined.height
    deduped = (
        combined.sort(["submitted_date", "arxiv_id"])
        .unique(subset=["arxiv_id"], keep="first", maintain_order=True)
        .sort(["submitted_date", "arxiv_id"])
    )
    write_parquet_atomic(deduped, output_path)
    return deduped.height, raw_count - deduped.height


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fetch arXiv abstracts via the Atom API and save to Parquet."
    )
    parser.add_argument(
        "--start",
        default=DEFAULT_START,
        help=f"Start month inclusive in YYYY-MM format (default: {DEFAULT_START}).",
    )
    parser.add_argument(
        "--end",
        default=DEFAULT_END,
        help=f"End month inclusive in YYYY-MM format (default: {DEFAULT_END}).",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        default=DEFAULT_CATEGORIES,
        help=(
            "arXiv categories to fetch "
            f"(default: {' '.join(DEFAULT_CATEGORIES)})."
        ),
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help=(
            "Fetch only 2020-01 and 2025-01 for the requested categories and "
            "write to data/raw/arxiv_smoke_test.parquet without touching the "
            "main dataset."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    categories: list[str] = args.categories
    if args.smoke_test:
        months = list(SMOKE_TEST_MONTHS)
        output_path = SMOKE_TEST_OUTPUT_PATH
    else:
        start_ym = parse_year_month(args.start)
        end_ym = parse_year_month(args.end)
        months = iter_months(start_ym, end_ym)
        output_path = MAIN_OUTPUT_PATH

    tasks = [(category, year, month) for category in categories for year, month in months]
    total_tasks = len(tasks)
    checkpoint_paths: list[Path] = []

    MONTHLY_DIR.mkdir(parents=True, exist_ok=True)
    mode_label = "SMOKE TEST" if args.smoke_test else "FULL FETCH"
    print(
        f"[{mode_label}] categories={categories} | months={len(months)} | "
        f"slices={total_tasks} | output={output_path}",
        flush=True,
    )

    with ArxivClient() as client:
        for idx, (category, year, month) in enumerate(tasks, start=1):
            ym_str = f"{year:04d}-{month:02d}"
            ckpt_path = monthly_checkpoint_path(category, year, month)
            checkpoint_paths.append(ckpt_path)

            if ckpt_path.exists():
                cached_rows = pl.scan_parquet(ckpt_path).select(pl.len()).collect().item()
                print(
                    f"[{idx:>{len(str(total_tasks))}}/{total_tasks}] "
                    f"{category:<7} {ym_str} | skipped (cached) | "
                    f"kept primary: {cached_rows:>5}",
                    flush=True,
                )
                continue

            df, fetched_count = fetch_month(client, category, year, month)
            write_parquet_atomic(df, ckpt_path)
            print(
                f"[{idx:>{len(str(total_tasks))}}/{total_tasks}] "
                f"{category:<7} {ym_str} | fetched: {fetched_count:>5} | "
                f"kept primary: {df.height:>5}",
                flush=True,
            )

    unique_count, duplicates_removed = merge_monthly_files(checkpoint_paths, output_path)
    print(
        f"Merged {len(checkpoint_paths)} monthly files -> {output_path} "
        f"({unique_count} unique papers, {duplicates_removed} duplicates removed)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Download raw data: MovieLens ratings and (optionally) TMDB movie metadata.

Usage (from the project root):

    python -m src.data.download                    # MovieLens + TMDB
    python -m src.data.download --skip-tmdb        # MovieLens only
    python -m src.data.download --tmdb-limit 200   # quick TMDB test run
    python -m src.data.download --force            # re-download MovieLens

The TMDB step is resumable: every movie is appended to a JSONL cache file as
soon as it's fetched, and movies already in the cache are skipped on re-runs.
"""


from __future__ import annotations

import argparse
import json
import logging
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

from src import config

logger = logging.getLogger(__name__)

TMDB_MOVIE_URL = "https://api.themoviedb.org/3/movie/{tmdb_id}"

# MovieLens
def _download_file(url: str, dest: Path, chunk_size: int = 1 << 20) -> None:
    """Stream a file to disk with a progress bar.

    Writes to a temporary ``.part`` file first so an interrupted download never
    leaves a corrupt file that looks complete.
    """
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))

        with open(tmp, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest.name
        ) as bar:
            for chunk in response.iter_content(chunk_size=chunk_size):
                f.write(chunk)
                bar.update(len(chunk))

    tmp.replace(dest)

def download_movielens(force: bool = False) -> Path:
    """Download and extract the MovieLens dataset. Returns the extracted folder."""
    config.ensure_dirs()
    target = config.MOVIELENS_DIR

    if (target / "ratings.csv").exists() and not force:
        logger.info("MovieLens already present at %s (use --force to re-download)", target)
        return target

    zip_path = config.RAW_DIR / f"{target.name}.zip"
    logger.info("Downloading MovieLens (%s) from %s", config.MOVIELENS_VERSION, config.MOVIELENS_URL)
    _download_file(config.MOVIELENS_URL, zip_path)

    logger.info("Extracting %s", zip_path.name)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(config.RAW_DIR)
    zip_path.unlink()

    missing  = [f for f in ("ratings.csv", "movies.csv", "links.csv") if not (target / f).exists()]
    if missing:
        raise FileNotFoundError(f"Expected files missing after extraction: {missing}")

    logger.info("MovieLens ready at %s", target)
    return target

# TMDB
def _slim_tmdb_record(raw: dict) -> dict:
    """Keep only the fields we need, so the cache file stays small."""
    credits = raw.get("credits") or {}
    cast = [c["name"] for c in (credits.get("cast") or [])[:10]]
    directors = [c["name"] for c in (credits.get("crew") or []) if c.get("job") == "Director"]
    return {
        "tmdb_id": raw["id"],
        "overview": raw.get("overview"),
        "tagline": raw.get("tagline"),
        "runtime": raw.get("runtime"),
        "release_date": raw.get("release_date"),
        "original_language": raw.get("original_language"),
        "budget": raw.get("budget"),
        "revenue": raw.get("revenue"),
        "popularity": raw.get("popularity"),
        "vote_average": raw.get("vote_average"),
        "vote_count": raw.get("vote_count"),
        "tmdb_genres": [g["name"] for g in (raw.get("genres") or [])],
        "cast": cast,
        "directors": directors,
    }

def _fetch_tmdb_movie(
        session: requests.Session, tmdb_id: int, api_key: str, retries: int = 5
) -> dict | None:
    """Fetch one movie (with credits). Returns None if all retries failed."""
    params = {"api_key": api_key, "append_to_response": "credits"}
    for attempt in range(retries):
        try:
            response = session.get(
                TMDB_MOVIE_URL.format(tmdb_id=tmdb_id), params=params, timeout=15
            )
        except requests.RequestException:
            time.sleep(2 ** attempt)
            continue

        if response.status_code == 200:
            return _slim_tmdb_record(response.json())
        if response.status_code == 404:
            # Movie no longer exists on TMDB; record it so we don't retry forever.
            return {"tmdb_id": tmdb_id, "not_found": True}
        if response.status_code in (401, 403):
            raise RuntimeError("TMDB rejected the API key. Check TMDB_API_KEY in your .env file.")
        if response.status_code == 429:
            time.sleep(int(response.headers.get("Retry-After", 2)))
            continue
        time.sleep(2**attempt)  # 5xx or anything unexpected: back off and retry
    return None

def _already_cached_ids(cache_file: Path) -> set[int]:
    if not cache_file.exists():
        return set()
    ids = set()
    with open(cache_file, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.add(json.loads(line)["tmdb_id"])
    return ids

def fetch_tmdb(limit: int | None = None) -> Path | None:
    """Fetch TMDB metadata for every MovieLens movie that has a tmdbId.

    Results are appended to ``data/raw/tmdb/movies.jsonl``. Returns the cache
    path, or None if no API key is configured.
    """
    if not config.TMDB_API_KEY:
        logger.warning(
            "TMDB_API_KEY is not set - skipping TMDB metadata. "
            "Get a free key at https://www.themoviedb.org/settings/api"
        )
        return None
    config.ensure_dirs()
    links = pd.read_csv(config.MOVIELENS_DIR / "links.csv")
    all_ids = links["tmdbId"].dropna().astype(int).unique().tolist()
    cached = _already_cached_ids(config.TMDB_CACHE_FILE)
    todo = [i for i in all_ids if i not in cached]
    if limit is not None:
        todo = todo[:limit]
    logger.info(
        "TMDB: %d movies total, %d cached, %d to fetch", len(all_ids), len(cached), len(todo)
    )
    if not todo:
        return config.TMDB_CACHE_FILE

    failed = 0
    with requests.Session() as session, open(
        config.TMDB_CACHE_FILE, "a", encoding="utf-8"
    ) as out, ThreadPoolExecutor(max_workers=config.TMDB_WORKERS) as pool:
        futures = {
            pool.submit(_fetch_tmdb_movie, session, tmdb_id, config.TMDB_API_KEY): tmdb_id
            for tmdb_id in todo
        }
        # Only the main thread writes to the file, so no locking is needed.
        for future in tqdm(as_completed(futures), total=len(futures), desc="TMDB"):
            record = future.result()
            if record is None:
                failed += 1
                continue
            out.write(json.dumps(record) + "\n")
            out.flush()
    if failed:
        logger.warning("%d movies failed after retries; re-run the script to retry them", failed)
    logger.info("TMDB cache written to %s", config.TMDB_CACHE_FILE)
    return config.TMDB_CACHE_FILE

# CLI

def main() -> None:
    parser = argparse.ArgumentParser(description="Download MovieLens and TMDB data.")
    parser.add_argument("--force", action="store_true", help="Re-download MovieLens.")
    parser.add_argument("--skip-tmdb", action="store_true", help="Don't fetch TMDB metadata.")
    parser.add_argument("--tmdb-limit", type=int, default=None, help="Max TMDB movies to fetch.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    download_movielens(force=args.force)
    if not args.skip_tmdb:
        fetch_tmdb(limit=args.tmdb_limit)

if __name__ == "__main__":
    main()

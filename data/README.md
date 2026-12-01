# Data

This folder holds all datasets. Everything except this README is gitignored, so
the data is never committed. Anyone can recreate it with the commands below.

```
data/
├── raw/            # Untouched downloads
│   ├── ml-latest-small/    (or ml-25m/)
│   │   ├── ratings.csv
│   │   ├── movies.csv
│   │   └── links.csv
│   └── tmdb/
│       └── movies.jsonl    # One JSON record per movie, cached
└── processed/      # Cleaned, analysis-ready files
    ├── ratings.parquet
    └── movies.parquet
```

## Sources

| Source | What it provides | Access |
|--------|------------------|--------|
| [MovieLens](https://grouplens.org/datasets/movielens/) | User ratings, titles, genres, and links to IMDb/TMDB IDs | Free download, no account needed |
| [TMDB API](https://www.themoviedb.org/documentation/api) | Plot summaries, cast, directors, runtime, budget, revenue | Free API key required |

## Getting the data

From the project root:

```bash
# 1. Install dependencies
pip install pandas pyarrow requests tqdm python-dotenv

# 2. (Optional but recommended) add your TMDB key
cp .env.example .env
#    then edit .env and set TMDB_API_KEY=your_key_here

# 3. Download raw data
python -m src.data.download

# 4. Clean and merge into data/processed/
python -m src.data.clean
```

Useful flags for the download step:

| Flag | Effect |
|------|--------|
| `--skip-tmdb` | Download MovieLens only (content-based models won't have plot text) |
| `--tmdb-limit 200` | Fetch only 200 movies from TMDB, handy for a quick test |
| `--force` | Re-download MovieLens even if it already exists |

The TMDB download is **resumable**. If it's interrupted or some requests fail,
just re-run the command and it picks up where it left off.

## Choosing a dataset size

Set `MOVIELENS_VERSION` in your `.env` (or environment):

| Value | Ratings | Movies | Users | TMDB fetch time (approx.) |
|-------|---------|--------|-------|---------------------------|
| `small` (default) | ~100K | ~9.7K | ~600 | 2-3 minutes |
| `25m` | ~25M | ~62K | ~162K | 20-30 minutes |

Start with `small` while developing, then switch to `25m` for the final results.

## Processed file schemas

### `ratings.parquet`

| Column | Type | Description |
|--------|------|-------------|
| `userId` | int32 | Anonymised user ID |
| `movieId` | int32 | MovieLens movie ID |
| `rating` | float32 | 0.5 to 5.0 in half-star steps |
| `timestamp` | datetime | When the rating was made |

Cleaning applied: invalid ratings removed, duplicate user/movie pairs collapsed
(latest kept), and users/movies with fewer than `MIN_USER_RATINGS` /
`MIN_MOVIE_RATINGS` ratings (default 5) iteratively dropped.

### `movies.parquet`

| Column | Type | Description |
|--------|------|-------------|
| `movieId` | int32 | MovieLens movie ID (join key to ratings) |
| `title` | str | Original title, e.g. `Toy Story (1995)` |
| `title_clean` | str | Title without the year |
| `year` | Int16 | Release year parsed from the title |
| `genres` | list[str] | e.g. `["Animation", "Comedy"]`; empty if none listed |
| `imdb_id`, `tmdb_id` | int | External IDs from `links.csv` |
| `overview`, `tagline` | str | Plot summary and tagline (TMDB) |
| `runtime`, `budget`, `revenue` | number | `NA` when unknown (TMDB) |
| `release_date` | datetime | Full release date (TMDB) |
| `original_language` | str | e.g. `en` |
| `popularity`, `vote_average`, `vote_count` | number | TMDB stats |
| `tmdb_genres` | list[str] | TMDB's genre labels |
| `cast` | list[str] | Top 10 billed actors |
| `directors` | list[str] | Director(s) |

TMDB columns are only present if you ran the download with an API key.

## Licensing and attribution

- **MovieLens**: for non-commercial research and education. Cite: F. Maxwell
  Harper and Joseph A. Konstan, *The MovieLens Datasets: History and Context*,
  ACM TiiS 5(4), 2015. Do not redistribute the data; point people to the
  GroupLens site instead.
- **TMDB**: *This product uses the TMDB API but is not endorsed or certified by
  TMDB.* Keep this notice in the project's main README and any live demo.
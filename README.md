# Mnemos

**Remember what you love. Discover what comes next.**

Mnemos is a hybrid movie recommendation engine that combines collaborative filtering with content-based recommendations. It includes an end-to-end data and model-training pipeline, an MLflow experiment-tracking workflow, a FastAPI inference service, and a Streamlit interface.

## What it does

- **Personalised recommendations:** recommend movies to users represented in the MovieLens training data.
- **Cold-start recommendations:** generate recommendations for a new user from a short list of movies they like.
- **Similar movies:** find films with similar plots, genres, directors, and cast, including catalogue movies with no ratings.
- **Explainable ranking:** expose the collaborative, content, and blended scores behind each recommendation.
- **Experiment tracking:** compare baselines, ALS models, content-based models, and hybrid configurations in MLflow.
- **Containerised serving:** run the API, UI, and MLflow tracking server with Docker Compose.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI --> API[FastAPI]
    API --> S[Recommendation Service]
    S --> H[Hybrid Recommender]
    H --> ALS[Implicit ALS]
    H --> TFIDF[TF-IDF Content Model]

    ML[MovieLens ratings] --> DP[Data and Feature Pipeline]
    TMDB[TMDB movie metadata] --> DP
    DP --> TR[Training and Evaluation]
    TR --> ALS
    TR --> TFIDF
    TR --> MLF[MLflow Tracking and Registry]
    TR --> ART[Joblib Model Artifact]
    ART --> API
```

## Recommendation approach

Mnemos blends two complementary signals:

1. **Collaborative filtering — Implicit ALS:** learns user–movie preference patterns from the rating interactions.
2. **Content-based filtering — TF-IDF:** represents movie descriptions and metadata as text features and scores candidates by content similarity.

The component scores are normalised and combined:

\[
S(u,i) = \alpha S_{\text{collaborative}}(u,i) +
(1-\alpha)S_{\text{content}}(u,i)
\]

The selected evaluation configuration uses a collaborative weight of `0.50` and `minmax` score normalisation. The system can also use the content signal for new users who provide liked movie IDs.

## Evaluation

The following results are from the recorded chronological train/validation/test experiment on the processed MovieLens small dataset.

- Processed data: **90,274 ratings**, **610 users**, and **3,650 movies**.
- Evaluation: per-user chronological split; relevance threshold of **4.0 stars**; ranking metrics at **K = 10**.
- Hybrid settings were selected on the validation split. The test split was held out for final comparison.
- The hybrid model's test Precision@10 improvement over Implicit ALS was assessed with a paired bootstrap.

| Model | Precision@10 | Recall@10 | NDCG@10 |
|---|---:|---:|---:|
| Popularity | 3.99% | 4.68% | 5.85% |
| Implicit ALS | 4.39% | 7.31% | 6.34% |
| Content TF-IDF | 2.84% | 3.07% | 3.91% |
| **Mnemos hybrid** | **5.23%** | **7.99%** | **7.93%** |

The hybrid improved test Precision@10 by **0.84 percentage points** over Implicit ALS. The paired-bootstrap 95% confidence interval for the difference was **+0.28 to +1.39 percentage points**.

These are offline results on the MovieLens small dataset, not a claim of production performance or a live-user A/B test.

## Tech stack

- **Language and data:** Python, pandas, NumPy, SciPy, scikit-learn, PyArrow
- **Recommendation models:** Implicit ALS, TF-IDF, hybrid score fusion
- **API:** FastAPI, Pydantic, Uvicorn
- **Frontend:** Streamlit
- **Experiment tracking:** MLflow Tracking and Model Registry
- **Deployment:** Docker, Docker Compose
- **Testing and quality:** pytest, Ruff

## Getting started

### Prerequisites

- Python 3.12 recommended (the Docker images use Python 3.12)
- Git
- Docker Desktop with Docker Compose (for containerised deployment)
- A TMDB API key is optional, but recommended for plot summaries, cast, and director metadata

### 1. Clone and install

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Mnemos

python -m venv .venv
```

Activate the environment:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install development and training dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
```

### 2. Download and prepare the data

Copy the example environment file and optionally add your TMDB API key:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux**
```bash
cp .env.example .env
```

Set `TMDB_API_KEY` in `.env` if you want TMDB metadata. Then run:

```bash
python -m src.data.download
python -m src.data.clean
python -m src.data.features
```

Without a TMDB key, download MovieLens only:

```bash
python -m src.data.download --skip-tmdb
```

The data is intentionally not committed to this repository. See [`data/README.md`](data/README.md) for dataset sources, schemas, and attribution details.

### 3. Train and export the model

Start the MLflow tracking server:

```bash
docker compose up -d mlflow
```

Point the training process at it:

**Windows PowerShell**
```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
```

**macOS / Linux**
```bash
export MLFLOW_TRACKING_URI=http://localhost:5000
```

Run the training and evaluation pipeline, then export the selected hybrid model:

```bash
python -m src.train --no-tune --export
```

To also register the artifact as a model version in MLflow:

```bash
python -m src.train --no-tune --register --model-name mnemos-hybrid
```

`--register` implies `--export`. The serving artifact is written to `models/hybrid.joblib` by default. The model file is generated locally and is not committed.

### 4. Run the application

**Local development — start the API**
```bash
uvicorn api.main:app --reload
```

**In a second terminal — start the Streamlit UI**
```bash
streamlit run app/streamlit_app.py
```

Open:

- Streamlit: http://localhost:8501
- FastAPI documentation: http://localhost:8000/docs
- API readiness: http://localhost:8000/ready
- MLflow: http://localhost:5000

### Docker Compose

After generating `models/hybrid.joblib`, run:

```bash
docker compose up --build -d mlflow api app
```

The services are exposed on localhost:

| Service | URL |
|---|---|
| Streamlit | http://localhost:8501 |
| FastAPI | http://localhost:8000 |
| FastAPI docs | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |

## API overview

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/recommend/{user_id}` | Personalised recommendations for a known user |
| `POST` | `/recommend/from-movies` | Cold-start recommendations from liked movie IDs |
| `GET` | `/similar/{movie_id}` | Find similar movies |
| `GET` | `/movies/search?q=...` | Search the movie catalogue |
| `GET` | `/movies/{movie_id}` | Retrieve movie details |
| `GET` | `/model` | Inspect the loaded model configuration |
| `GET` | `/health` | API liveness check |
| `GET` | `/ready` | Model readiness check |

Example cold-start request:

```json
{
  "movie_ids": [1, 260, 1196],
  "k": 10
}
```

## Tests and linting

```bash
python -m pytest -v
python -m ruff check .
```

The test suite covers model behaviour, evaluation, API endpoints, Streamlit interactions, artifact handling, and the MLflow training workflow.

## Data sources and attribution

- **MovieLens:** ratings and movie catalogue data from [GroupLens](https://grouplens.org/datasets/movielens/). The dataset is provided for research and educational use; do not redistribute the dataset from this repository.
- **TMDB:** movie metadata from [The Movie Database](https://www.themoviedb.org/). This product uses the TMDB API but is not endorsed or certified by TMDB.

See [`data/README.md`](data/README.md) for the full dataset notes and citation.

---

*Mnemos is an educational and portfolio project. Offline recommendation metrics should not be interpreted as a guarantee of real-world user satisfaction.*

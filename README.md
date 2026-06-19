# CineMatch 🎬

**Smart Movie Recommendation System** — content-based ML recommendations powered by the TMDB dataset, scikit-learn cosine similarity, and Gemini AI emotion detection.

---

## Features

| Feature | Detail |
|---|---|
| **5 recommendation engines** | Overall tags · Genre · Cast · Production studio · Keywords |
| **Emotion-based discovery** | 7 moods mapped to genre/keyword preferences |
| **AI face analysis** | Gemini 2.5 Flash reads a selfie and picks your mood automatically |
| **ONNX fallback** | Local FER+ inference via OpenCV — no API key needed |
| **Live TMDB data** | Posters, cast bios, director, budget, revenue fetched on demand |
| **5,000+ films** | Full `tmdb_5000_movies` + `tmdb_5000_credits` dataset |

---

## Project Structure

```
cinematch/
├── processing/
│   ├── __init__.py
│   ├── preprocess.py        # Data pipeline · TMDB API · recommendation engine
│   ├── emotion_service.py   # Gemini → ONNX/OpenCV emotion detection chain
│   └── app_data.py          # Thread-safe singleton data loader
│
├── static/
│   ├── css/main.css         # Full cinematic design system
│   ├── js/main.js           # Shared JS: API client · cards · pagination
│   └── img/no-poster.svg    # Fallback poster image
│
├── templates/
│   ├── base.html            # Master layout (nav + footer)
│   ├── index.html           # Hero homepage + featured films
│   ├── browse.html          # Paginated browse + live search
│   ├── discover.html        # Movie-based + emotion-based recommendations
│   └── movie_detail.html    # Full detail: poster · stats · cast · similar
│
├── tools/
│   ├── bootstrap_emotion_test_set.py   # Download labelled test images
│   ├── collect_emotion_test_images.py  # Collect via webcam
│   └── evaluate_emotion_accuracy.py    # Run accuracy evaluation
│
├── tests/
│   └── emotion_test_images/            # Labelled images (created by tools)
│
├── Files/                              # Auto-created on first run
│   ├── tmdb_5000_credits.csv           # ← YOU must place these here
│   ├── tmdb_5000_movies.csv            # ← YOU must place these here
│   ├── movies_dict.pkl                 # Auto-generated pickle cache
│   ├── new_df_dict.pkl
│   ├── movies2_dict.pkl
│   ├── similarity_tags_tags.pkl        # 5 similarity matrices
│   ├── similarity_tags_genres.pkl
│   ├── similarity_tags_tcast.pkl
│   ├── similarity_tags_tprduction_comp.pkl
│   └── similarity_tags_keywords.pkl
│
├── flask_app.py             # Flask app factory + all routes
├── run_app.py               # Entry point
└── requirements.txt
```

---

## Quick Start

### 1. Clone / download the project

### 2. Place TMDB CSV files
Download from Kaggle: **TMDB 5000 Movie Dataset**
```
Files/
  tmdb_5000_credits.csv
  tmdb_5000_movies.csv
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Set API keys
Create a `.env` file in the project root:
```env
# For live TMDB poster/cast fetching (has a built-in fallback key)
TMDB_API_KEY=your_tmdb_key_here

# For Gemini AI emotion detection
GOOGLE_API_KEY=your_google_key_here
```
Or export directly:
```bash
export GOOGLE_API_KEY=your_google_key_here
```

### 5. Run
```bash
python run_app.py
```

Open **http://localhost:5000** in your browser.

> **First run:** builds 3 DataFrame pickles + 5 similarity matrices (~30–60 seconds).
> Subsequent starts load from cache and are fast (~2–3 seconds).

---

## Pages

| URL | Description |
|---|---|
| `/` | Hero homepage with featured films |
| `/browse` | Paginated film library with live search |
| `/discover` | Movie-based + emotion-based recommendations |
| `/movie/<id>` | Full film detail with cast, stats, similar films |

---

## API Reference

All JSON endpoints are under `/api/`.

### Status
```
GET /api/status
→ { ready: bool, movie_count: int }
```

### Movies
```
GET /api/movies?page=1&per_page=24
GET /api/movies/search?q=inception
GET /api/movies/<id>
GET /api/movies/<id>/poster
GET /api/movies/<id>/cast?photos=true&limit=10
GET /api/movies/titles
```

### Recommendations
```
POST /api/recommendations
Body: { movie_title, type, top_n }
      type: tags | genres | cast | production | keywords

POST /api/recommendations/by-emotion
Body: { emotion, top_n }
      emotion: angry | disgust | fear | happy | neutral | sad | surprise
```

### Emotion Analysis
```
POST /api/emotion/analyze
Content-Type: multipart/form-data
Field: image (JPEG / PNG / WEBP, max 8 MB)

→ { dominant_emotion, confidence, scores: {...}, model_backend }
```

---

## Emotion Detection Backends

The service tries backends **in order** and uses the first that succeeds:

1. **Google Gemini 2.5 Flash** — requires `GOOGLE_API_KEY` environment variable
2. **OpenCV + FER+ ONNX** — requires `pip install opencv-python-headless`; model auto-downloads on first use

If neither backend is available, `/api/emotion/analyze` returns HTTP 503 with an `error_code` field explaining what to install.

---

## Evaluation Tools

```bash
# Download labelled test images automatically (GitHub dataset):
python tools/bootstrap_emotion_test_set.py --per-class 20

# Or collect your own via webcam:
python tools/collect_emotion_test_images.py --per-emotion 8

# Run accuracy evaluation:
python tools/evaluate_emotion_accuracy.py
python tools/evaluate_emotion_accuracy.py --verbose   # show each prediction
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `TMDB_API_KEY` | bundled key | TMDB v3 API key |
| `GOOGLE_API_KEY` | — | Gemini API key (emotion detection) |
| `FLASK_HOST` | `0.0.0.0` | Bind address |
| `FLASK_PORT` | `5000` | Bind port |
| `FLASK_DEBUG` | `0` | Set to `1` for Flask debug mode |

---

## Architecture Decisions

- **No global mutable state** — `AppData` singleton owns all DataFrames; loaded once at startup behind a threading lock.
- **`@require_data` decorator** — single guard replaces repeated 503-check blocks across all routes.
- **One cast endpoint** — `?photos=true` param controls whether TMDB person calls are made; no duplicate routes.
- **Async poster loading** — browse page renders titles instantly, then fetches posters via `GET /api/movies/<id>/poster` per card.
- **Vectorised emotion matching** — pandas `.str.contains()` mask instead of `iterrows()` loop.
- **LRU-cached TMDB calls** — `fetch_poster` and `fetch_person_details` are cached in-process; repeated requests hit memory, not the network.
- **Gemini → ONNX fallback chain** — clean backend abstraction; swap or extend without touching Flask routes.

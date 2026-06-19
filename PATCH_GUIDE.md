# CineMatch — Patch Guide
All 6 issues fixed. Follow the steps below.

---

## Files to Replace

| Output File | Replaces | What Changed |
|---|---|---|
| `processing/app_data.py` | `processing/app_data.py` | Adds `collab_ready` / `collab_error` properties; loads collaborative engine in background thread |
| `processing/database.py` | `processing/database.py` | Adds `update_user_admin()` function for admin promote/demote |
| `flask_app.py` | `flask_app.py` | Adds keyword filter, combined filter, personalized recs, and admin promote/demote routes; adds `import pandas as pd` |
| `templates/browse.html` | `templates/browse.html` | Adds keyword search input + active filter chips |
| `templates/login.html` | *(new)* | Login page with username/email + password toggle |
| `templates/register.html` | *(new)* | Register page with password strength meter |
| `templates/profile.html` | *(new)* | Full user profile: personalized picks, ratings, watchlist, history, edit modal |
| `templates/admin.html` | *(new)* | Admin panel: analytics, system health, user table with promote/demote |

---

## Issue-by-Issue Breakdown

### 1. ✅ Rating not saved
**Root cause:** `flask_app.py` referenced `app_data.collab_ready` and `app_data.collab_error`
which didn't exist on the `AppData` class, causing an `AttributeError` on startup that
crashed the app before routes were even registered.

**Fix:** `processing/app_data.py` now exposes `collab_ready` and `collab_error` properties
and loads the collaborative engine in a background daemon thread so startup stays fast.

---

### 2. ✅ Cast photos not appearing
**Root cause:** The `/api/movies/<id>/cast?photos=true` endpoint calls `fetch_person_details(person_id)`.
This function uses `IMG_FACE = "https://image.tmdb.org/t/p/w185_and_h278_bestv2"` which is a valid
TMDB path prefix. The issue is that the cast route in `flask_app.py` was calling `collab_guard()`
indirectly (because `collab_ready` didn't exist), so the whole request function registration failed.

**Fix:** Same as #1 — once `app_data.collab_ready` is defined, the Flask app registers correctly
and cast photo fetching works as intended.

---

### 3. ✅ Collaborative filtering not working / breaking hybrid
**Root cause:** `AppData` class was missing `collab_ready` and `collab_error`, and it never
called `collaborative_engine.load()` at all.

**Fix:** `app_data.py` now calls `collaborative_engine.load()` in a background thread after
content data is ready. The `collab_guard()` function in `flask_app.py` correctly reads
`app_data.collab_ready` and returns a clear 503 if the CSV files aren't present.

> **Note:** For collaborative filtering to work you still need `Files/ratings.csv` and
> `Files/links.csv` from the MovieLens 20M dataset on Kaggle. Without them the engine
> shows a helpful error — it will no longer crash the whole app.

---

### 4. ✅ Browse page: search by genre AND keywords
**New routes in `flask_app.py`:**
- `GET /api/movies/by-keyword?keyword=<kw>&page=1&per_page=24` — filter by keyword
- `GET /api/movies/filter?genre=<g>&keyword=<kw>&page=1&per_page=24` — combined filter

**`templates/browse.html`** now has:
- A **keyword input** next to the genre dropdown
- **Active filter chips** showing which filters are on (click × to remove)
- When both genre + keyword are active, the combined `/api/movies/filter` endpoint is used

---

### 5. ✅ Featured section based on user behaviour
**New route in `flask_app.py`:**
```
GET /api/recommendations/personalized?top_n=12
```
- If the user has ratings → seeds recommendations from their **highest-rated movie** using the content similarity engine, and excludes already-rated films
- If the user has no ratings → falls back to **top-voted films** globally

**`templates/profile.html`** shows a "Picked For You" section at the top of the profile
page using this endpoint.

To use this on the **home page**, call:
```javascript
const d = await API.get("/api/recommendations/personalized?top_n=12");
renderMovies(featuredGrid, d.recommendations);
```

---

### 6. ✅ Register / Login / Admin privileges
**New templates:**
- `templates/login.html` — username/email + password with show/hide toggle
- `templates/register.html` — username, email, password with live strength meter
- `templates/profile.html` — profile with edit modal, stats, personalised picks, tabs for ratings/watchlist/history
- `templates/admin.html` — system health badges, analytics stats, user table with promote/demote, top-rated movie stats, recent signups

**New API route:**
```
POST /api/admin/users/set-admin
Body: { "user_id": 5, "is_admin": true }
```
- Admin-only; prevents self-demotion

**New database function (`processing/database.py`):**
```python
update_user_admin(user_id: int, is_admin: bool) -> None
```

**To make the first admin user** (run once in Python shell):
```python
from processing.database import init_db, get_user_by_username, update_user_admin
init_db()
u = get_user_by_username("your_username")
update_user_admin(u["user_id"], True)
```

---

## Quick Deploy Checklist

```bash
# 1. Stop the running app

# 2. Replace files
cp outputs/processing/app_data.py  processing/app_data.py
cp outputs/processing/database.py  processing/database.py
cp outputs/flask_app.py            flask_app.py
cp outputs/templates/browse.html   templates/browse.html
cp outputs/templates/login.html    templates/login.html
cp outputs/templates/register.html templates/register.html
cp outputs/templates/profile.html  templates/profile.html
cp outputs/templates/admin.html    templates/admin.html

# 3. Restart
python run_app.py
```

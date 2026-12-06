# Evidence: optional API, Docker and tests

Screenshots taken on the author's Windows machine (Python 3.13.5, Dec 6, 2026).

| File | What it shows |
|---|---|
| `01_pytest_12_passed.png` | `python -m pytest -q` with the API extras installed: 12 passed (7 core + 5 API tests) |
| `02_api_health.png` | `uvicorn api.app:app` running locally; `GET /health` returns `{"status":"ok","model":"Random Forest (expanded)"}` |
| `03_api_docs_overview.png` | Auto-generated API documentation at `/docs` |
| `04_api_docs_score_request.png` | Request schema for `POST /score` |
| `05_api_score_200.png` | `POST /score` for fictional listing demo-03: score 0.6783, priority High, review_now true (same as `src/score_listings.py`) |
| `06_api_score_422.png` | Same request with `Type: 9`: HTTP 422 with "Type: codes outside [1, 2]" |
| `07_docker_version.png` | Docker Desktop client and engine running |
| `08_docker_build.png` | `docker build -t petfinder-api .` finished (7/7 steps) |
| `09_docker_run_health.png` | `docker run --rm -p 8000:8000 petfinder-api`; `GET /health` returns 200 from inside the container |
| `10_docker_load_and_test.png` | `docker run --rm petfinder-api python src/load_and_test.py`: the reload test passes inside the container |

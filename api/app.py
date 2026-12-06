"""Optional FastAPI service (bonus extension).

Install the extra packages, then start from the repository root:
    pip install -r requirements-api.txt
    uvicorn api.app:app --port 8000
Open http://127.0.0.1:8000/docs for the interactive documentation.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from petfinder import __version__
from petfinder.data import DataValidationError
from petfinder.service import load_model_and_card, score_records

app = FastAPI(title="PetFinder review-list API", version=__version__,
              description="Ranks adoption listings by estimated chance of a long wait (>100 days).")


class Listing(BaseModel):
    PetID: str | None = None
    Type: int = Field(..., description="1 = dog, 2 = cat")
    Name: str | None = ""
    Age: int = Field(..., ge=0, description="months")
    Breed1: int
    Breed2: int = 0
    Gender: int
    Color1: int
    Color2: int = 0
    Color3: int = 0
    MaturitySize: int
    FurLength: int
    Vaccinated: int
    Dewormed: int
    Sterilized: int
    Health: int
    Quantity: int = Field(1, ge=1)
    Fee: float = Field(0, ge=0)
    State: int
    VideoAmt: int = Field(0, ge=0)
    PhotoAmt: float = Field(0, ge=0)
    Description: str | None = ""


class ScoreRequest(BaseModel):
    listings: list[Listing] = Field(..., min_length=1)
    capacity: int | None = Field(None, ge=1, description="listings staff can review now")


@app.get("/health")
def health() -> dict:
    _, card = load_model_and_card()
    return {"status": "ok", "model": card["model_name"]}


@app.post("/score")
def score(request: ScoreRequest) -> dict:
    try:
        rows = score_records([l.model_dump() for l in request.listings], request.capacity)
    except DataValidationError as err:  # e.g. Type=5 passes type checks but is not a valid code
        raise HTTPException(status_code=422, detail=str(err)) from err
    return {"count": len(rows), "results": rows}

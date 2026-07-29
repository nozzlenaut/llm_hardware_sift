from __future__ import annotations

from fastapi import FastAPI, HTTPException, status

from .models import BenchmarkResult
from .storage import append_result, load_results
from .version import VERSION

app = FastAPI(
    title="LLM Hardware Sift API",
    version=VERSION,
    description="Collect standardized community LLM benchmark results.",
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/results", response_model=list[BenchmarkResult])
def list_results() -> list[BenchmarkResult]:
    return load_results()


@app.post("/results", response_model=BenchmarkResult, status_code=status.HTTP_201_CREATED)
def create_result(result: BenchmarkResult) -> BenchmarkResult:
    existing_ids = {item.result_id for item in load_results()}
    if result.result_id in existing_ids:
        raise HTTPException(status_code=409, detail="This result_id already exists")
    append_result(result)
    return result

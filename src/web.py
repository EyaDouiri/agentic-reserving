"""Local web interface for the reserving investigator.

Run with::

    python -m src.web

The API is intentionally small: portfolio catalog, evaluation results, and
asynchronous investigation jobs that the browser polls for live trace updates.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.agent import Agent, AgentConfig
from src.dashboard import build_dashboard
from src.catalog import (
    CACHE_PATH,
    filter_rows,
    fallback_payload,
    load_catalog,
    build_catalog,
)
from src.data import DataError, PortfolioNotFound, resolve_portfolio
from src.engine.kpis import EXPENSE_RATIO_HYPOTHESIS
from src.engine.methods import available_methods
from src.engine.store import default_store
from src.llm import HeuristicClient, LLMConfigError, OpenAICompatibleClient
from src.tools import INVESTIGATION_TOOLS, ToolBox

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = Path(__file__).resolve().parent / "web_static"
EVAL_PATH = ROOT / "eval" / "results" / "eval_results.json"
REPORT_PATH = ROOT / "eval" / "results" / "eval_report.md"
DOCS_PATH = ROOT / "README.mdx"

LOB_LABELS = {
    "comauto": "Commercial auto",
    "medmal": "Medical malpractice",
    "othliab": "Other liability",
    "ppauto": "Private passenger auto",
    "prodliab": "Products liability",
    "wkcomp": "Workers' compensation",
}

CATALOG_LOCK = threading.Lock()
CATALOG: dict[str, Any] | None = None
CATALOG_BUILDING = False
CATALOG_PROGRESS: dict[str, int] | None = None
EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="investigation")
JOBS: dict[str, "Job"] = {}
JOBS_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _catalog_payload() -> dict[str, Any]:
    global CATALOG
    with CATALOG_LOCK:
        if CATALOG is not None:
            return CATALOG
    payload = load_catalog()
    if payload is not None:
        with CATALOG_LOCK:
            CATALOG = payload
        return payload
    return fallback_payload()


def _catalog_worker() -> None:
    global CATALOG, CATALOG_BUILDING, CATALOG_PROGRESS
    try:
        payload = build_catalog(progress=_catalog_progress)
        with CATALOG_LOCK:
            CATALOG = payload
    except Exception as exc:  # the interface still works without the catalog
        print(f"[web] catalogue indisponible: {exc}", flush=True)
    finally:
        with CATALOG_LOCK:
            CATALOG_BUILDING = False
            CATALOG_PROGRESS = None


def _catalog_progress(done: int, total: int) -> None:
    global CATALOG_PROGRESS
    with CATALOG_LOCK:
        CATALOG_PROGRESS = {"done": done, "total": total}


def ensure_catalog() -> None:
    global CATALOG, CATALOG_BUILDING
    with CATALOG_LOCK:
        if CATALOG is not None or CATALOG_BUILDING:
            return
    cached = load_catalog()
    if cached is not None:
        with CATALOG_LOCK:
            CATALOG = cached
        return
    with CATALOG_LOCK:
        if CATALOG_BUILDING:
            return
        CATALOG_BUILDING = True
    threading.Thread(target=_catalog_worker, name="catalog-builder", daemon=True).start()


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_catalog()
    yield


app = FastAPI(title="Reserving Investigator", version="1.1.0", lifespan=lifespan)


@app.middleware("http")
async def revalidate_interface(request, call_next):
    """Make browsers revalidate the interface files so an update is never stale."""

    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/assets/"):
        response.headers["Cache-Control"] = "no-cache"
    return response


def _eval_payload() -> dict[str, Any]:
    if not EVAL_PATH.exists():
        return {"available": False, "summary": {}, "rows": []}
    try:
        data = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"available": False, "summary": {}, "rows": []}
    rows = []
    for row in data.get("rows", []):
        truth = row.get("truth", {})
        checks = row.get("checks", {})
        rows.append(
            {
                "insurer": row.get("insurer"),
                "lob": row.get("lob"),
                "client": row.get("client"),
                "technical_result": truth.get("technical_result"),
                "premium": truth.get("premium"),
                "loss_ratio": truth.get("loss_ratio"),
                "combined_ratio": truth.get("combined_ratio"),
                "late_development": truth.get("late_development"),
                "late_factor": truth.get("late_factor"),
                "diagnosis": truth.get("diagnosis"),
                "market_position": truth.get("market_position"),
                "market_median": truth.get("market_median"),
                "top_year": truth.get("top_year"),
                "top_year_contribution": truth.get("top_year_contribution"),
                "iterations": row.get("iterations"),
                "elapsed_seconds": row.get("elapsed_seconds"),
                "checks": checks,
                "final": row.get("final"),
                "verification": row.get("verification"),
            }
        )
    report = ""
    if REPORT_PATH.exists():
        report = REPORT_PATH.read_text(encoding="utf-8")
    return {
        "available": True,
        "generated_at": data.get("generated_at"),
        "client": data.get("client"),
        "config": data.get("config"),
        "summary": data.get("summary", {}),
        "rows": rows,
        "report": report,
        "scenarios": data.get("scenarios", []),
    }


@dataclass
class Job:
    id: str
    insurer: str
    lob: str
    client: str
    expense_ratio: float
    max_iterations: int
    question: str
    timeout_seconds: float
    conversation_history: list[dict[str, str]] = field(default_factory=list)
    model: str | None = None
    model_switches: list[dict[str, str]] = field(default_factory=list)
    status: str = "queued"
    created_at: str = field(default_factory=_now)
    started_at: str | None = None
    finished_at: str | None = None
    entries: list[dict[str, Any]] = field(default_factory=list)
    evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    final: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    stop_reason: str | None = None
    error: str | None = None
    iterations: int = 0
    elapsed_seconds: float | None = None
    trace_path: str | None = None
    trace: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def public(self) -> dict[str, Any]:
        with self.lock:
            progress = min(1.0, self.iterations / max(1, self.max_iterations))
            return {
                "id": self.id,
                "portfolio": {"insurer": self.insurer, "lob": self.lob},
                "client": self.client,
                "model": self.model,
                "model_switches": list(self.model_switches),
                "config": {
                    "expense_ratio": self.expense_ratio,
                    "max_iterations": self.max_iterations,
                    "timeout_seconds": self.timeout_seconds,
                },
                "question": self.question,
                "status": self.status,
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_seconds": self.elapsed_seconds,
                "iterations": self.iterations,
                "progress": progress,
                "entries": [entry for entry in self.entries if entry.get("kind") != "thought"],
                "final": self.final,
                "verification": self.verification,
                "stop_reason": self.stop_reason,
                "error": self.error,
                "trace_path": self.trace_path,
                "evidence_ids": sorted(self.evidence),
            }

    def export(self) -> dict[str, Any]:
        payload = self.public()
        payload.pop("lock", None)
        with self.lock:
            payload["evidence"] = [self.evidence[key] for key in sorted(self.evidence)]
            trace = dict(self.trace) if self.trace else None
            if trace is not None:
                trace["entries"] = [
                    entry for entry in trace.get("entries", []) if entry.get("kind") != "thought"
                ]
            payload["trace"] = trace
        return payload


def _cleanup_jobs() -> None:
    with JOBS_LOCK:
        if len(JOBS) <= 60:
            return
        finished = sorted(
            (job for job in JOBS.values() if job.status in ("done", "failed")),
            key=lambda job: job.created_at,
        )
        for job in finished[: max(0, len(JOBS) - 60)]:
            JOBS.pop(job.id, None)


def _make_client(name: str):
    if name == "heuristic":
        return HeuristicClient(), "heuristic"
    if name == "llm":
        return OpenAICompatibleClient.from_env(), "llm"
    try:
        return OpenAICompatibleClient.from_env(), "llm"
    except LLMConfigError:
        return HeuristicClient(), "heuristic"


def _run_job(job_id: str) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        return
    started = time.perf_counter()
    with job.lock:
        job.status = "running"
        job.started_at = _now()
    try:
        portfolio = resolve_portfolio({"insurer": job.insurer, "lob": job.lob})
        client, client_name = _make_client(job.client)
        with job.lock:
            job.client = client_name

        def on_entry(entry: dict[str, Any]) -> None:
            with job.lock:
                job.entries.append(entry)
                try:
                    job.iterations = max(job.iterations, int(entry.get("step") or 0))
                except (TypeError, ValueError):
                    pass

        def on_tool(envelope: dict[str, Any]) -> None:
            evidence_id = envelope.get("evidence_id")
            if evidence_id:
                with job.lock:
                    job.evidence[str(evidence_id)] = envelope

        toolbox = ToolBox(expense_ratio=job.expense_ratio)
        config = AgentConfig(
            max_iterations=job.max_iterations,
            timeout_seconds=job.timeout_seconds,
            trace_dir="traces",
            save_trace=True,
            on_entry=on_entry,
            on_tool=on_tool,
        )
        run = Agent(
            portfolio,
            client,
            toolbox=toolbox,
            config=config,
            question=job.question,
            conversation_history=job.conversation_history,
        ).run()
        # Keep the chat useful during shared-pool rate limits or upstream outages.
        # Any LLM run without a valid conclusion (provider error, time or iteration
        # budget exhausted) is answered by the local analyst, which reads the same
        # stored results and therefore answers in seconds.
        if client_name == "llm" and run.final is None:
            provider_error = run.error or "Erreur fournisseur inconnue"
            run_stop = run.stop_reason
            fallback_toolbox = ToolBox(expense_ratio=job.expense_ratio)
            fallback_config = AgentConfig(
                max_iterations=job.max_iterations,
                timeout_seconds=job.timeout_seconds,
                trace_dir="traces",
                save_trace=True,
                on_entry=on_entry,
                on_tool=on_tool,
            )
            run = Agent(
                portfolio,
                HeuristicClient(),
                toolbox=fallback_toolbox,
                config=fallback_config,
                question=job.question,
                conversation_history=job.conversation_history,
            ).run()
            run.trace["provider_error"] = provider_error
            run.trace["fallback_client"] = "heuristic"
            run.trace["fallback_notice"] = (
                ("Le fournisseur LLM était indisponible. " if run_stop == "llm_error" else
                 "Le modèle de langage n'a pas conclu dans le temps imparti. ")
                + "Cette réponse a été produite par l'analyste local, à partir des mêmes résultats stockés.")
            client_name = "heuristic_fallback"
        with job.lock:
            job.client = client_name
            if hasattr(client, "active_model"):
                job.model = client.active_model if client_name == "llm" else None
                job.model_switches = list(getattr(client, "switches", []))
            job.entries = [dict(entry) for entry in run.trace.get("entries", [])]
            job.evidence = dict(run.evidence)
            job.final = run.final
            job.verification = run.verification
            job.stop_reason = run.stop_reason
            job.error = run.error
            job.iterations = run.iterations
            job.trace_path = run.trace_path
            job.trace = run.trace
            job.elapsed_seconds = round(time.perf_counter() - started, 2)
            job.status = "done" if run.final is not None else "failed"
            job.finished_at = _now()
    except (PortfolioNotFound, ValueError, DataError, LLMConfigError) as exc:
        with job.lock:
            job.status = "failed"
            job.error = str(exc)
            job.elapsed_seconds = round(time.perf_counter() - started, 2)
            job.finished_at = _now()
    except Exception as exc:  # keep the API alive and expose the error to the UI
        with job.lock:
            job.status = "failed"
            job.error = f"{type(exc).__name__}: {exc}"
            job.elapsed_seconds = round(time.perf_counter() - started, 2)
            job.finished_at = _now()


class ConversationTurn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(min_length=1, max_length=4000)


class InvestigationRequest(BaseModel):
    insurer: str = Field(min_length=1)
    lob: str = Field(min_length=1)
    client: Literal["heuristic", "llm", "auto"] = "heuristic"
    expense_ratio: float = Field(default=EXPENSE_RATIO_HYPOTHESIS, ge=0.0, le=1.0)
    max_iterations: int = Field(default=12, ge=1, le=16)
    timeout_seconds: float = Field(default=420.0, ge=10.0, le=900.0)
    question: str = Field(
        default="Pourquoi le résultat technique de ce portefeuille est-il négatif ?",
        min_length=1,
        max_length=2000,
    )
    history: list[ConversationTurn] = Field(default_factory=list, max_length=6)


@app.get("/api/health")
@app.get("/health", include_in_schema=False)
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/meta")
def meta() -> dict[str, Any]:
    ensure_catalog()
    catalog = _catalog_payload()
    rows = catalog.get("rows", [])
    lobs = []
    for code, label in LOB_LABELS.items():
        count = sum(1 for row in rows if row.get("lob") == code)
        if count:
            lobs.append({"code": code, "label": label, "count": count})
    with CATALOG_LOCK:
        ready = CATALOG is not None
        building = CATALOG_BUILDING
        progress = dict(CATALOG_PROGRESS) if CATALOG_PROGRESS else None
    model = os.getenv("LLM_MODEL") or os.getenv("OPENAI_MODEL")
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = (os.getenv("LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL", "")).lower()
    if "openrouter.ai" in base_url:
        provider = "OpenRouter"
    elif "sambanova.ai" in base_url:
        provider = "SambaNova"
    elif "groq.com" in base_url:
        provider = "Groq"
    else:
        provider = "OpenAI-compatible"
    eval_payload = _eval_payload()
    return {
        "app": "Reserving Investigator",
        "version": "1.0.0",
        "n_portfolios": len(rows),
        "n_negative": catalog.get("n_negative"),
        "n_lobs": len(lobs),
        "lobs": lobs,
        "origins": {"first": 1988, "last": 1997},
        "development_lags": {"first": 12, "last": 120, "step": 12},
        "catalog_ready": ready,
        "catalog_building": building,
        "catalog_progress": progress,
        "catalog_generated_at": catalog.get("generated_at"),
        "catalog_expense_ratio": catalog.get("expense_ratio"),
        "catalog_cache": str(CACHE_PATH.relative_to(ROOT)),
        "llm": {
            "available": bool(api_key and model),
            "model": model,
            "provider": provider,
        },
        "tools": list(INVESTIGATION_TOOLS),
        "methods": [spec.public() for spec in available_methods()],
        "store": default_store().stats(),
        "eval": {
            "available": eval_payload.get("available", False),
            "summary": eval_payload.get("summary", {}),
            "n_scenarios": len(eval_payload.get("scenarios", [])),
            "generated_at": eval_payload.get("generated_at"),
            "client": eval_payload.get("client"),
        },
        "server_time": _now(),
    }


@app.get("/api/portfolios")
def portfolios(
    search: str = "",
    lob: str = "",
    negative: bool = False,
    min_premium: float = 0.0,
    sort: str = "loss",
    limit: int = Query(default=100, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    ensure_catalog()
    catalog = _catalog_payload()
    with CATALOG_LOCK:
        ready = CATALOG is not None
    items, total = filter_rows(
        catalog.get("rows", []),
        search=search,
        lob=lob,
        negative=negative,
        min_premium=min_premium,
        sort=sort,
        limit=limit,
        offset=offset,
    )
    return {
        "items": items,
        "total": total,
        "limit": limit,
        "offset": offset,
        "catalog_ready": ready,
        "generated_at": catalog.get("generated_at"),
        "expense_ratio": catalog.get("expense_ratio"),
        "lob_labels": LOB_LABELS,
    }


@app.get("/api/methods")
def methods() -> dict[str, Any]:
    return {"items": [spec.public() for spec in available_methods()]}


@app.get("/api/dashboard")
def dashboard(
    insurer: str,
    lob: str,
    expense_ratio: float = Query(default=EXPENSE_RATIO_HYPOTHESIS, ge=0.0, le=1.0),
) -> dict[str, Any]:
    try:
        portfolio = resolve_portfolio({"insurer": insurer, "lob": lob})
    except (PortfolioNotFound, ValueError, DataError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return build_dashboard(portfolio, expense_ratio)


@app.get("/api/eval")
def evaluation() -> dict[str, Any]:
    return _eval_payload()


@app.get("/api/eval/report", response_class=PlainTextResponse)
def evaluation_report() -> str:
    if not REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="Rapport d'évaluation absent")
    return REPORT_PATH.read_text(encoding="utf-8")


@app.get("/api/docs", response_class=PlainTextResponse)
def documentation() -> str:
    if not DOCS_PATH.exists():
        raise HTTPException(status_code=404, detail="Documentation absente")
    return DOCS_PATH.read_text(encoding="utf-8")


@app.post("/api/jobs", status_code=202)
def create_job(request: InvestigationRequest) -> dict[str, Any]:
    try:
        resolve_portfolio({"insurer": request.insurer, "lob": request.lob})
    except (PortfolioNotFound, ValueError, DataError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if request.client == "llm":
        try:
            OpenAICompatibleClient.from_env()
        except LLMConfigError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    job = Job(
        id=uuid.uuid4().hex[:12],
        insurer=request.insurer,
        lob=request.lob,
        client=request.client,
        expense_ratio=request.expense_ratio,
        max_iterations=request.max_iterations,
        question=request.question,
        timeout_seconds=request.timeout_seconds,
        conversation_history=[
            {"question": turn.question, "answer": turn.answer}
            for turn in request.history
        ],
    )
    with JOBS_LOCK:
        JOBS[job.id] = job
    _cleanup_jobs()
    EXECUTOR.submit(_run_job, job.id)
    return job.public()


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Investigation introuvable")
    return job.public()


@app.get("/api/jobs/{job_id}/evidence")
def get_evidence(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Investigation introuvable")
    with job.lock:
        evidence = [job.evidence[key] for key in sorted(job.evidence)]
    return {"items": evidence, "total": len(evidence)}


@app.get("/api/jobs/{job_id}/export")
def export_job(job_id: str) -> JSONResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Investigation introuvable")
    payload = job.export()
    filename = f"investigation_{job.insurer}_{job.lob}_{job.id}.json".replace(" ", "_")
    return JSONResponse(
        payload,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


app.mount("/assets", StaticFiles(directory=WEB_DIR), name="assets")


@app.get("/", include_in_schema=False)
def index() -> HTMLResponse:
    """Serve the interface with asset URLs versioned by modification time."""

    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    for name in ("styles.css", "dashboard.js", "app.js"):
        version = int((WEB_DIR / name).stat().st_mtime)
        html = html.replace(f'/assets/{name}"', f'/assets/{name}?v={version}"')
    return HTMLResponse(html)


@app.get("/favicon.svg", include_in_schema=False)
def favicon() -> FileResponse:
    return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")


@app.get("/favicon.ico", include_in_schema=False)
def favicon_ico() -> FileResponse:
    return FileResponse(WEB_DIR / "favicon.svg", media_type="image/svg+xml")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interface web du reserving investigator.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-open", action="store_true", help="Ne pas ouvrir le navigateur.")
    parser.add_argument("--build-catalog", action="store_true", help="Recalculer le catalogue puis quitter.")
    args = parser.parse_args(argv)

    if args.build_catalog:
        payload = build_catalog(progress=lambda done, total: print(f"[catalog] {done}/{total}"))
        print(f"[catalog] {payload['n_portfolios']} portefeuilles -> {CACHE_PATH}")
        return 0

    import uvicorn

    if not args.no_open:
        threading.Timer(1.2, lambda: webbrowser.open(f"http://{args.host}:{args.port}")).start()
    print(f"[web] http://{args.host}:{args.port}", flush=True)
    uvicorn.run("src.web:app", host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

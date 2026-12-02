import time

from fastapi.testclient import TestClient

from src.catalog import filter_rows
from src.web import app


def test_catalog_filtering_and_sorting():
    rows = [
        {
            "insurer": "Alpha",
            "lob": "ppauto",
            "is_negative": True,
            "total_premium": 100.0,
            "technical_result": -20.0,
            "loss_ratio": 1.2,
        },
        {
            "insurer": "Beta",
            "lob": "medmal",
            "is_negative": False,
            "total_premium": 300.0,
            "technical_result": 30.0,
            "loss_ratio": 0.8,
        },
        {
            "insurer": "Gamma",
            "lob": "ppauto",
            "is_negative": True,
            "total_premium": 200.0,
            "technical_result": -10.0,
            "loss_ratio": 1.1,
        },
    ]

    page, total = filter_rows(rows, search="ppauto", negative=True, sort="loss")
    assert total == 2
    assert [row["insurer"] for row in page] == ["Alpha", "Gamma"]

    page, total = filter_rows(rows, lob="medmal", min_premium=250)
    assert total == 1
    assert page[0]["insurer"] == "Beta"

    page, total = filter_rows(rows, sort="premium", limit=1)
    assert total == 3
    assert page[0]["insurer"] == "Beta"


def test_web_static_pages_and_metadata():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        assert client.get("/health").json() == {"status": "ok"}

        index = client.get("/")
        assert index.status_code == 200
        assert "Reserving Investigator" in index.text
        assert "/assets/app.js" in index.text

        styles = client.get("/assets/styles.css")
        assert styles.status_code == 200
        assert "--teal:" in styles.text

        script = client.get("/assets/app.js")
        assert script.status_code == 200
        assert "async function runInvestigation" in script.text

        favicon = client.get("/favicon.svg")
        assert favicon.status_code == 200
        assert "image/svg+xml" in favicon.headers["content-type"]

        meta = client.get("/api/meta")
        assert meta.status_code == 200
        payload = meta.json()
        assert payload["n_portfolios"] >= 775
        assert payload["n_lobs"] == 6
        assert payload["origins"] == {"first": 1988, "last": 1997}


def test_web_portfolio_api_and_docs():
    with TestClient(app) as client:
        response = client.get(
            "/api/portfolios",
            params={"search": "State Farm", "lob": "ppauto", "limit": 10},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["total"] >= 1
        assert payload["items"][0]["insurer"] == "State Farm Mut Grp"
        assert payload["items"][0]["lob"] == "ppauto"

        docs = client.get("/api/docs")
        assert docs.status_code == 200
        assert "Résultat technique" in docs.text

        report = client.get("/api/eval/report")
        assert report.status_code == 200
        assert "10/10" in report.text or "10 / 10" in report.text


def test_meta_identifies_sambanova_provider(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://api.sambanova.ai/v1")
    with TestClient(app) as client:
        meta = client.get("/api/meta")
        assert meta.status_code == 200
        assert meta.json()["llm"]["provider"] == "SambaNova"


def test_meta_identifies_openrouter_provider(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
    with TestClient(app) as client:
        meta = client.get("/api/meta")
        assert meta.status_code == 200
        assert meta.json()["llm"]["provider"] == "OpenRouter"


def test_web_investigation_job_lifecycle():
    with TestClient(app) as client:
        created = client.post(
            "/api/jobs",
            json={
                "insurer": "State Farm Mut Grp",
                "lob": "ppauto",
                "client": "heuristic",
                "max_iterations": 8,
                "expense_ratio": 0.25,
                "history": [
                    {
                        "question": "Quelles années portent le résultat ?",
                        "answer": "L’année la plus récente semble contribuer à la perte.",
                    }
                ],
            },
        )
        assert created.status_code == 202
        job = created.json()
        assert job["status"] in {"queued", "running"}
        job_id = job["id"]

        deadline = time.monotonic() + 30
        while True:
            current = client.get(f"/api/jobs/{job_id}").json()
            if current["status"] in {"done", "failed"}:
                break
            assert time.monotonic() < deadline, "investigation did not finish"
            time.sleep(0.1)

        assert current["status"] == "done", current.get("error")
        assert current["final"] is not None
        assert len(current["entries"]) >= 4
        assert all(entry["kind"] != "thought" for entry in current["entries"])
        assert current["verification"]["sourced"] is True

        evidence = client.get(f"/api/jobs/{job_id}/evidence")
        assert evidence.status_code == 200
        assert evidence.json()["total"] >= 2
        assert all("evidence_id" in item for item in evidence.json()["items"])

        exported = client.get(f"/api/jobs/{job_id}/export")
        assert exported.status_code == 200
        assert "attachment;" in exported.headers["content-type"] or "attachment" in exported.headers.get(
            "content-disposition", ""
        )
        assert exported.json()["final"]["conclusion"]
        assert all(entry["kind"] != "thought" for entry in exported.json()["trace"]["entries"])


def test_web_rejects_unknown_portfolio_and_llm_without_configuration(monkeypatch):
    with TestClient(app) as client:
        missing = client.post(
            "/api/jobs",
            json={"insurer": "Portefeuille inconnu", "lob": "ppauto"},
        )
        assert missing.status_code == 404

        monkeypatch.delenv("LLM_API_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        unconfigured = client.post(
            "/api/jobs",
            json={
                "insurer": "State Farm Mut Grp",
                "lob": "ppauto",
                "client": "llm",
            },
        )
        assert unconfigured.status_code == 400


def test_dashboard_and_methods_endpoints():
    with TestClient(app) as client:
        methods = client.get("/api/methods").json()["items"]
        assert {"chainladder_paid", "bornhuetter_ferguson"} <= {item["name"] for item in methods}

        response = client.get("/api/dashboard", params={"insurer": "State Farm Mut Grp", "lob": "ppauto"})
        assert response.status_code == 200
        payload = response.json()
        sections = payload["sections"]
        assert {"get_kpis", "data_quality", "trend_analysis", "method_sensitivity", "run_backtest", "triangles"} <= set(sections)
        assert payload["errors"] == {}
        assert len(sections["triangles"]["paid"]) == 10
        assert payload["sources"]["get_kpis"]["run_id"]

        # Opening the same portfolio again reads the stored run.
        again = client.get("/api/dashboard", params={"insurer": "State Farm Mut Grp", "lob": "ppauto"}).json()
        assert again["sources"]["method_sensitivity"]["cache"] == "memory"

        assert client.get("/api/dashboard", params={"insurer": "Nobody", "lob": "ppauto"}).status_code == 404

        index = client.get("/")
        assert "/assets/app.js?v=" in index.text
        assert index.headers["cache-control"] == "no-cache"

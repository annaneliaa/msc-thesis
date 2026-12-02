"""Tests for thesis.api.main.

The app loads a model at import time; conftest.py patches load_model
so these tests run without real model artifacts on disk.
"""

# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------


def test_health_ok(client):
    r = client.get("/health")
    assert r.status_code == 200


def test_health_body(client):
    r = client.get("/health")
    assert r.json() == {"status": "ok"}


def test_health_is_idempotent(client):
    r1 = client.get("/health")
    r2 = client.get("/health")
    assert r1.json() == r2.json()


# ---------------------------------------------------------------------------
# Unknown routes
# ---------------------------------------------------------------------------


def test_unknown_route_returns_404(client):
    r = client.get("/nonexistent")
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# /predict  (uncomment when the endpoint is wired up)
# ---------------------------------------------------------------------------

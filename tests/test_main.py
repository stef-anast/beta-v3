import pytest
import numpy as np
import requests
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, Mock
import os

# Set the admin API key as an environment variable BEFORE the app is imported.
# This ensures that main.py reads our test key when it's first loaded.
MOCK_API_KEY = "test-key-for-pytest"
os.environ['ADMIN_API_KEY'] = MOCK_API_KEY

from main import app
from app import allwyn

# --- Fixtures ---

@pytest.fixture
def allwyn_settings(monkeypatch):
    monkeypatch.setenv("ALLWYN_SERVICE_URL", "http://coupon.test:9000/")
    monkeypatch.setenv("ALLWYN_SERVICE_TIMEOUT_SECONDS", "42.5")


@pytest.fixture
def client():
    """A TestClient that can be used to make requests to the app."""
    with TestClient(app) as c:
        yield c

# --- Test Cases ---

def test_read_root(client):
    """Test the health check endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"message": "Welcome to the Match Prediction API!"}

@pytest.mark.asyncio
async def test_get_predictions_invalid_date_format(client):
    """Test predictions endpoint with a badly formatted date."""
    response = client.get("/predictions/2023-13-40")  # Invalid date
    assert response.status_code == 400
    assert "Invalid date format" in response.json()["detail"]

@pytest.mark.asyncio
async def test_get_predictions_model_not_loaded(client):
    """Test predictions endpoint when the model is not loaded in the app state."""
    # Temporarily modify app state for this test
    original_model_state = app.state.ml_models
    app.state.ml_models = {'best_model': None}

    response = client.get("/predictions/2023-01-01")
    assert response.status_code == 503
    assert "Model not loaded" in response.json()["detail"]

    # Restore state to not affect other tests
    app.state.ml_models = original_model_state

@pytest.mark.usefixtures("allwyn_settings")
@pytest.mark.parametrize(
    ("event_status", "scores", "expected_score", "expected_result"),
    [
        ("ACTIVE", [], None, None),
        (
            "FINISHED",
            {"HalfTimeResult": "1:0", "FullTimeResult": "2:2", "EndResult": "3:2"},
            "2 - 2",
            "Χ",
        ),
        ("FINISHED", {"HalfTimeResult": "1:0"}, None, None),
        ("FINISHED", {"FullTimeResult": "-:-"}, None, None),
    ],
)
def test_get_predictions_uses_allwyn_coupon(
    client, monkeypatch, event_status, scores, expected_score, expected_result
):
    model = Mock(classes_=["1", "2", "Χ"])
    model.predict.return_value = ["2"]
    model.predict_proba.return_value = np.array([[0.2, 0.55, 0.25]])
    monkeypatch.setitem(app.state.ml_models, "best_model", model)
    db_session = Mock(side_effect=AssertionError("Predictions should fetch fixtures from Allwyn"))
    monkeypatch.setattr("main.async_session", db_session)

    odds = [
        {"id": "4", "v": 1.84, "st": "ACTIVE"},
        {"id": "1", "v": 3.8, "st": "ACTIVE"},
        {"id": "3", "v": 3.15, "st": "ACTIVE"},
    ]
    market = {"id": "1", "st": "ACTIVE", "odds": odds}
    event = {
        "id": "13485351",
        "st": event_status,
        "dt": "2026-12-03T00:00:00+02:00",
        "c": "",
        "hm": {"n": "Ρεκολέτα"},
        "aw": {"n": "Σαν Λούις"},
        "loc": {"id": "CHIL"},
        "lg": {"id": "426"},
        "m": [{"id": "18:2.5", "st": "ACTIVE"}, market],
        "scr": scores,
    }
    suspended_odds = [{**odds[0], "st": "SUSPENDED"}, *odds[1:]]
    coupon_response = Mock()
    coupon_response.json.return_value = {
        "locMap": {"CHIL": {"n": "Χιλή"}},
        "lgMap": {"426": {"n": "Πριμέρα Ντιβιζιόν Β"}},
        "events": {
            "content": [
                event,
                {**event, "id": "2", "m": [{**market, "st": "SUSPENDED"}]},
                {**event, "id": "3", "m": [{**market, "odds": suspended_odds}]},
                {**event, "id": "4", "dt": "2026-12-03T22:00:00Z"},
            ]
        },
    }
    get_coupon = Mock(return_value=coupon_response)
    monkeypatch.setattr(allwyn.requests, "get", get_coupon)

    response = client.get("/predictions/2026-12-03")

    assert response.status_code == 200
    assert response.json() == [{
        "id": 13485351,
        "matchDate": "2026-12-03",
        "competition": "Χιλή - Πριμέρα Ντιβιζιόν Β",
        "time": "00:00",
        "matchCode": "13485351",
        "teamHome": "Ρεκολέτα",
        "teamAway": "Σαν Λούις",
        "odds1": 3.8,
        "oddsX": 3.15,
        "odds2": 1.84,
        "score": expected_score,
        "result": expected_result,
        "predictedResult": "2",
        "prob1": 0.2,
        "probX": 0.25,
        "prob2": 0.55,
    }]
    get_coupon.assert_called_once_with("http://coupon.test:9000/coupon/2026-12-03", timeout=42.5)
    features = model.predict.call_args.args[0]
    assert features.columns.tolist() == ["odds_1", "odds_x", "odds_2"]
    assert features.iloc[0].tolist() == [3.8, 3.15, 1.84]
    db_session.assert_not_called()


@pytest.mark.usefixtures("allwyn_settings")
@pytest.mark.parametrize(
    ("coupon", "error", "expected_status"),
    [
        ({"events": {"content": []}}, None, 404),
        ({"events": {}}, None, 502),
        (None, requests.HTTPError("403 Forbidden"), 502),
    ],
)
def test_get_predictions_handles_empty_and_failed_coupons(client, monkeypatch, coupon, error, expected_status):
    model = Mock()
    monkeypatch.setitem(app.state.ml_models, "best_model", model)
    coupon_response = Mock()
    coupon_response.raise_for_status.side_effect = error
    coupon_response.json.return_value = coupon
    monkeypatch.setattr(allwyn.requests, "get", Mock(return_value=coupon_response))

    response = client.get("/predictions/2026-12-03")

    assert response.status_code == expected_status
    model.predict.assert_not_called()


@pytest.mark.usefixtures("allwyn_settings")
@pytest.mark.parametrize("variable", ["ALLWYN_SERVICE_URL", "ALLWYN_SERVICE_TIMEOUT_SECONDS"])
def test_get_predictions_requires_allwyn_settings(client, monkeypatch, variable):
    monkeypatch.delenv(variable)
    monkeypatch.setitem(app.state.ml_models, "best_model", Mock())
    get_coupon = Mock()
    monkeypatch.setattr(allwyn.requests, "get", get_coupon)

    response = client.get("/predictions/2026-12-03")

    assert response.status_code == 502
    get_coupon.assert_not_called()


def test_admin_endpoint_unauthorized(client):
    """Test that admin endpoints are protected against missing API keys."""
    response = client.post("/admin/clear-data")  # No API key header
    assert response.status_code == 403
    assert response.json()["detail"] == "Not authenticated"

def test_admin_endpoint_wrong_key(client):
    """Test that admin endpoints are protected against incorrect API keys."""
    response = client.post(
        "/admin/clear-data",
        headers={"X-API-Key": "this-is-the-wrong-key"}
    )
    assert response.status_code == 403
    assert "Could not validate credentials" in response.json()["detail"]

@pytest.mark.asyncio
async def test_admin_clear_data_authorized(client):
    """Test the happy path for an authorized admin request, mocking the DB."""
    # Mock the database dependency for this single test
    app.dependency_overrides['get_db'] = lambda: AsyncMock()

    response = client.post(
        "/admin/clear-data",
        headers={"X-API-Key": MOCK_API_KEY}
    )
    assert response.status_code == 200
    assert "All match data has been cleared" in response.json()["message"]

    # Clear the override after the test
    app.dependency_overrides.clear()

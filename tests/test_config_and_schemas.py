from datetime import date, timedelta

import pytest
from pydantic import ValidationError

from backend.config import DEFAULT_MODEL, validate_model
from backend.schemas import TravelRequest


def test_model_allowlist_accepts_supported_model():
    assert validate_model(DEFAULT_MODEL) == DEFAULT_MODEL


def test_model_allowlist_rejects_unknown_model():
    with pytest.raises(ValueError, match="Unsupported model"):
        validate_model("unknown/model")


def test_travel_dates_must_be_ordered():
    with pytest.raises(ValidationError, match="End date"):
        TravelRequest(
            origin="Mumbai",
            destination="Tokyo",
            start_date=date.today() + timedelta(days=3),
            end_date=date.today(),
            travelers=2,
            budget=1000,
            currency="USD",
            interests=["Food"],
        )


def test_travel_duration_is_bounded():
    with pytest.raises(ValidationError, match="31 days"):
        TravelRequest(
            origin="Mumbai",
            destination="Tokyo",
            start_date=date.today(),
            end_date=date.today() + timedelta(days=31),
            travelers=2,
            budget=1000,
            currency="USD",
            interests=["Food"],
        )


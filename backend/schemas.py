from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from backend.config import DEFAULT_MODEL, validate_model


class ModelRequest(BaseModel):
    model: str = DEFAULT_MODEL

    @field_validator("model")
    @classmethod
    def model_is_allowed(cls, value: str) -> str:
        return validate_model(value)


class ValidateKeyRequest(ModelRequest):
    pass


class EmailRequest(ModelRequest):
    raw_email: str = Field(min_length=10, max_length=50_000)


class SearchRequest(ModelRequest):
    question: str = Field(min_length=3, max_length=2_000)


class TravelRequest(ModelRequest):
    origin: str = Field(min_length=2, max_length=120)
    destination: str = Field(min_length=2, max_length=120)
    start_date: date
    end_date: date
    travelers: int = Field(ge=1, le=20)
    budget: float = Field(gt=0, le=100_000_000)
    currency: str = Field(min_length=3, max_length=8)
    interests: list[str] = Field(min_length=1, max_length=12)
    pace: Literal["Relaxed", "Balanced", "Packed"] = "Balanced"
    notes: str = Field(default="", max_length=2_000)

    @model_validator(mode="after")
    def dates_are_ordered(self) -> "TravelRequest":
        if self.end_date < self.start_date:
            raise ValueError("End date must be on or after start date.")
        if (self.end_date - self.start_date).days > 30:
            raise ValueError("Trips are limited to 31 days in this demo.")
        return self


class EmailExtraction(BaseModel):
    subject: str | None = Field(description="Email subject, or null when it is absent")
    content: str = Field(description="Cleaned email body with signatures and quoted history removed")
    intent: str = Field(description="Short intent label, such as request, complaint, update, or sales inquiry")
    intent_explanation: str = Field(description="One concise sentence explaining the intent")


class ItineraryDay(BaseModel):
    day: int
    date: str
    title: str
    activities: list[str]
    meals: list[str] = Field(default_factory=list)
    transport: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ItineraryDraft(BaseModel):
    overview: str
    days: list[ItineraryDay]
    assumptions: list[str] = Field(default_factory=list)


class BudgetItem(BaseModel):
    category: str
    estimated_cost: float = Field(ge=0)
    note: str


class ReviewedTravelPlan(BaseModel):
    overview: str
    days: list[ItineraryDay]
    budget_breakdown: list[BudgetItem]
    total_estimate: float = Field(ge=0)
    currency: str
    risks: list[str]
    recommendations: list[str]
    disclaimer: str


class Source(BaseModel):
    title: str
    url: str
    snippet: str = ""

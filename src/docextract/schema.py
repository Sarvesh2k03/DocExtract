from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DateRange(BaseModel):
    """Normalized date span. Month precision is sufficient for resumes."""

    model_config = ConfigDict(extra="forbid")

    start: str | None = Field(default=None, description="YYYY-MM or null")
    end: str | Literal["Present"] | None = Field(default=None, description="YYYY-MM, Present, or null")

    @field_validator("start", "end")
    @classmethod
    def validate_date(cls, value: str | None) -> str | None:
        if value is None or value == "Present":
            return value
        if len(value) == 7 and value[4] == "-" and value[:4].isdigit() and value[5:].isdigit():
            month = int(value[5:])
            if 1 <= month <= 12:
                return value
        raise ValueError("dates must be YYYY-MM, Present, or null")


class EducationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    institution: str
    degree: str
    field: str | None = None
    graduation_year: int | None = Field(default=None, ge=1950, le=2035)


class ExperienceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company: str
    title: str
    dates: DateRange
    location: str | None = None
    responsibilities: list[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)


class ResumeExtraction(BaseModel):
    """Target schema for every model output."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    email: str | None = None
    phone: str | None = None
    location: str | None = None
    links: list[str] = Field(default_factory=list)
    summary: str | None = None
    skills: list[str] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    experience: list[ExperienceItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)

    @field_validator("email")
    @classmethod
    def validate_email(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if "@" in value and "." in value.rsplit("@", 1)[-1]:
            return value
        raise ValueError("email must be a valid email-like address")


def empty_resume() -> ResumeExtraction:
    return ResumeExtraction()

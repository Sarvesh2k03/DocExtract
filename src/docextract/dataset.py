from __future__ import annotations

import json
import random
from pathlib import Path

from docextract.schema import DateRange, EducationItem, ExperienceItem, ProjectItem, ResumeExtraction


FIRST_NAMES = [
    "Aarav", "Maya", "Jordan", "Priya", "Ethan", "Sophia", "Liam", "Nora",
    "Mateo", "Leah", "Arjun", "Iris", "Noah", "Aisha", "Owen", "Zara",
]
LAST_NAMES = [
    "Patel", "Rivera", "Chen", "Johnson", "Shah", "Kim", "Garcia", "Nguyen",
    "Singh", "Brown", "Williams", "Davis", "Miller", "Lopez", "Wilson", "Khan",
]
CITIES = [
    "San Francisco, CA", "Austin, TX", "Seattle, WA", "Boston, MA", "Denver, CO",
    "Chicago, IL", "New York, NY", "Atlanta, GA", "Raleigh, NC", "Phoenix, AZ",
]
SCHOOLS = [
    "University of Michigan", "Georgia Tech", "UC Berkeley", "Purdue University",
    "University of Washington", "Arizona State University", "Northeastern University",
]
DEGREES = ["B.S.", "M.S.", "B.A.", "M.Eng.", "MBA"]
FIELDS = ["Computer Science", "Data Science", "Information Systems", "Statistics", "Business Analytics"]
COMPANIES = [
    "BrightLayer Analytics", "Northstar Health", "FinEdge Labs", "Clearwater AI",
    "CivicCloud", "RetailOps", "VectorWorks", "Atlas Payments", "NovaGrid",
]
TITLES = [
    "Data Analyst", "Machine Learning Engineer", "Product Analyst", "Software Engineer",
    "Analytics Engineer", "Data Scientist", "Business Intelligence Developer",
]
SKILLS = [
    "Python", "SQL", "Pandas", "scikit-learn", "PyTorch", "AWS", "Docker",
    "FastAPI", "Streamlit", "Tableau", "dbt", "Airflow", "Spark", "NLP",
    "LLM evaluation", "MLOps", "PostgreSQL", "Looker", "GitHub Actions",
]
CERTS = ["AWS Cloud Practitioner", "Databricks Lakehouse Fundamentals", "Google Data Analytics", "Azure AI Fundamentals"]


def _month(rng: random.Random) -> str:
    return f"{rng.randint(2016, 2025)}-{rng.randint(1, 12):02d}"


def _safe_slug(value: str) -> str:
    return value.lower().replace(" ", ".").replace("-", ".")


def make_example(example_id: int, rng: random.Random, hard: bool = False) -> dict[str, object]:
    first = rng.choice(FIRST_NAMES)
    last = rng.choice(LAST_NAMES)
    name = f"{first} {last}"
    location = rng.choice(CITIES)
    email = f"{_safe_slug(first)}.{_safe_slug(last)}{example_id}@example.com"
    phone = f"+1-555-{rng.randint(200, 999)}-{rng.randint(1000, 9999)}"
    links = [f"https://linkedin.com/in/{_safe_slug(first)}-{_safe_slug(last)}", f"https://github.com/{first.lower()}{last.lower()}"]
    skills = rng.sample(SKILLS, rng.randint(7, 12))

    grad_year = rng.randint(2017, 2026)
    education = [
        EducationItem(
            institution=rng.choice(SCHOOLS),
            degree=rng.choice(DEGREES),
            field=rng.choice(FIELDS),
            graduation_year=grad_year,
        )
    ]
    if rng.random() < 0.18:
        education.append(
            EducationItem(
                institution=rng.choice(SCHOOLS),
                degree=rng.choice(DEGREES),
                field=rng.choice(FIELDS),
                graduation_year=grad_year - rng.randint(2, 4),
            )
        )

    exp_count = rng.randint(1, 3)
    experience: list[ExperienceItem] = []
    for idx in range(exp_count):
        start = _month(rng)
        end = "Present" if idx == 0 and rng.random() < 0.55 else _month(rng)
        experience.append(
            ExperienceItem(
                company=rng.choice(COMPANIES),
                title=rng.choice(TITLES),
                dates=DateRange(start=start, end=end),
                location=location if rng.random() < 0.45 else rng.choice(CITIES),
                responsibilities=[
                    f"Built {rng.choice(['dashboards', 'pipelines', 'models', 'APIs'])} with {rng.choice(skills)}",
                    f"Improved {rng.choice(['reporting SLA', 'forecast accuracy', 'data quality', 'review time'])} by {rng.randint(8, 38)}%",
                ],
            )
        )

    projects = [
        ProjectItem(
            name=f"{rng.choice(['Customer', 'Resume', 'Risk', 'Revenue'])} {rng.choice(['Classifier', 'Explorer', 'Extractor', 'Monitor'])}",
            description=f"Productionized a {rng.choice(['ranking', 'classification', 'extraction', 'forecasting'])} workflow.",
            technologies=rng.sample(skills, min(3, len(skills))),
        )
    ]
    certifications = rng.sample(CERTS, rng.randint(0, 2))
    summary = f"{rng.choice(TITLES)} with experience in {', '.join(skills[:3])} and measurable delivery in production teams."

    target = ResumeExtraction(
        name=name,
        email=email,
        phone=phone,
        location=location,
        links=links,
        summary=summary,
        skills=skills,
        education=education,
        experience=experience,
        projects=projects,
        certifications=certifications,
    )

    text = render_resume_text(target, rng, hard=hard)
    return {
        "id": f"resume_{example_id:05d}",
        "source": "synthetic_template_v1",
        "hard_case": hard,
        "text": text,
        "target": target.model_dump(mode="json"),
    }


def render_resume_text(target: ResumeExtraction, rng: random.Random, hard: bool = False) -> str:
    sections = [
        target.name or "",
        f"{target.email} | {target.phone} | {target.location}",
        "Links: " + " ; ".join(target.links),
        "",
        "SUMMARY",
        target.summary or "",
        "",
        "SKILLS",
        ", ".join(target.skills),
        "",
        "EXPERIENCE",
    ]
    for job in target.experience:
        sections.append(f"{job.title} - {job.company} - {job.location or ''}")
        sections.append(f"{job.dates.start or 'Unknown'} to {job.dates.end or 'Unknown'}")
        for resp in job.responsibilities:
            sections.append(f"- {resp}")
    sections.extend(["", "EDUCATION"])
    for edu in target.education:
        sections.append(f"{edu.degree} {edu.field or ''}, {edu.institution}, {edu.graduation_year or ''}".strip())
    if target.projects:
        sections.extend(["", "PROJECTS"])
        for project in target.projects:
            sections.append(f"{project.name}: {project.description or ''} Tech: {', '.join(project.technologies)}")
    if target.certifications:
        sections.extend(["", "CERTIFICATIONS", "; ".join(target.certifications)])

    text = "\n".join(sections)
    if hard:
        transforms = [
            lambda s: s.replace("EXPERIENCE", "WORK HISTORY").replace("EDUCATION", "ACADEMIC BACKGROUND"),
            lambda s: s.replace(" | ", "\n"),
            lambda s: s.replace(" to Present", " - Current"),
            lambda s: "OCR CONFIDENCE 0.71\n" + s.replace(",", " , "),
            lambda s: s.replace("SKILLS\n", "TOOLS / TECH\n"),
        ]
        for transform in rng.sample(transforms, rng.randint(1, 3)):
            text = transform(text)
    return text


def build_dataset(output_dir: Path, n_examples: int = 1800, seed: int = 13) -> dict[str, int]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    examples = [make_example(i, rng, hard=(i % 10 == 0 or i % 37 == 0)) for i in range(n_examples)]
    hard_examples = [item for item in examples if item["hard_case"]]
    regular_examples = [item for item in examples if not item["hard_case"]]
    rng.shuffle(hard_examples)
    rng.shuffle(regular_examples)

    hard_holdout_count = min(len(hard_examples), max(20, n_examples // 40))
    hard_holdout = hard_examples[:hard_holdout_count]
    remaining_examples = regular_examples + hard_examples[hard_holdout_count:]
    rng.shuffle(remaining_examples)

    train_end = int(len(remaining_examples) * 0.74)
    val_end = int(len(remaining_examples) * 0.86)
    splits = {
        "train": remaining_examples[:train_end],
        "val": remaining_examples[train_end:val_end],
        "test": remaining_examples[val_end:],
        "test_hard": hard_holdout,
    }

    for split, rows in splits.items():
        with (output_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    metadata = {
        "n_examples": n_examples,
        "seed": seed,
        "splits": {split: len(rows) for split, rows in splits.items()},
        "source": "synthetic_template_v1",
        "leakage_policy": "candidate ids are generated once, shuffled, and written to exactly one split; hard cases are reserved before train/val/test assignment",
    }
    (output_dir / "dataset_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata["splits"]


def load_jsonl(path: Path) -> list[dict[str, object]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows

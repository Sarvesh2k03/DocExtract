ZERO_SHOT_PROMPT = """You extract structured data from resumes.
Return only JSON matching the ResumeExtraction schema. Do not add commentary.
Resume text:
{resume_text}
"""

FEW_SHOT_PROMPT = """You extract structured data from resumes.
Return only JSON matching the ResumeExtraction schema.

Example behavior:
1. Preserve dates at YYYY-MM precision when present.
2. Use null for missing scalar fields and [] for missing lists.
3. Do not hallucinate skills, companies, schools, or links.
4. Map WORK HISTORY to experience and ACADEMIC BACKGROUND to education.

Resume text:
{resume_text}
"""

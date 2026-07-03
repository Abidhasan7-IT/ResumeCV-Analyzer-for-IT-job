How it works

Overall Match Score: TF-IDF vectorizes the resume and job description, then
computes cosine similarity between them (0–100%). This is a lightweight,
no-API-key approach — good semantic overlap without needing an LLM.
Matched / Missing Skills: A curated dictionary of ~150 common tech, data,
cloud, and soft skills is checked against both documents to show what
overlaps and what's missing.
Other Frequent JD Terms: TF-IDF is also used to pull out the job
description's most distinctive terms (including 2-word phrases) that don't
appear anywhere in the resume — catching things outside the curated skill list.

Usage

Upload your resume (PDF, DOCX, or TXT).
Paste or upload the job description.
Click Analyze Match.
Review your score, matched/missing keywords, and download a text report.
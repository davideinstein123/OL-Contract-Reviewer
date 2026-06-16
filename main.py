import os
import io
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
import anthropic
import pdfplumber

load_dotenv()

app = FastAPI(title="OL Contract Reviewer")

BASE_DIR = Path(__file__).parent
CRITERIA_PATH = BASE_DIR / "criteria.md"
STATIC_DIR = BASE_DIR / "static"

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/criteria")
async def get_criteria():
    if not CRITERIA_PATH.exists():
        return JSONResponse({"criteria": ""})
    return JSONResponse({"criteria": CRITERIA_PATH.read_text(encoding="utf-8")})


class CriteriaUpdate(BaseModel):
    criteria: str


@app.post("/criteria")
async def save_criteria(body: CriteriaUpdate):
    CRITERIA_PATH.write_text(body.criteria, encoding="utf-8")
    return JSONResponse({"status": "ok"})


@app.post("/review")
async def review_contract(
    file: UploadFile = File(...),
    criteria_override: str = Form(None),
):
    # Extract text from uploaded file
    content_type = file.content_type or ""
    file_bytes = await file.read()

    if "pdf" in content_type or file.filename.lower().endswith(".pdf"):
        try:
            with pdfplumber.open(io.BytesIO(file_bytes)) as pdf:
                pages = [page.extract_text() or "" for page in pdf.pages]
            contract_text = "\n\n".join(pages).strip()
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {e}")
    else:
        try:
            contract_text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            contract_text = file_bytes.decode("latin-1")

    if not contract_text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the file.")

    # Load criteria
    if criteria_override is not None and criteria_override.strip():
        criteria = criteria_override.strip()
    elif CRITERIA_PATH.exists():
        criteria = CRITERIA_PATH.read_text(encoding="utf-8").strip()
    else:
        criteria = "Review the contract for standard commercial risks and flag any unusual or concerning clauses."

    # Build system prompt
    system_prompt = f"""You are a senior commercial contracts lawyer reviewing contracts on behalf of Orange Line, an Australian technology consultancy.

Your task is to review the provided contract against the following criteria and produce a clear, structured report for the Orange Line team.

## Review Criteria

{criteria}

## Output Format

Produce a markdown report with:
1. **Executive Summary** – 2-4 sentence overview of the contract and your overall assessment.
2. **Key Findings** – A section for each criterion above. For each, state: status (✅ Acceptable / ⚠️ Needs Attention / ❌ Unacceptable / ➖ Not Addressed), a brief explanation, and any recommended action or redline suggestion.
3. **Recommended Next Steps** – Prioritised list of actions before signing.

Be concise, specific, and practical. Quote relevant contract language where helpful. Flag anything that could expose Orange Line to unusual risk."""

    # Call Claude
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="ANTHROPIC_API_KEY is not set.")

    client = anthropic.Anthropic(api_key=api_key)

    try:
        with client.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=4096,
            thinking={"type": "adaptive"},
            system=system_prompt,
            messages=[
                {
                    "role": "user",
                    "content": f"Please review the following contract:\n\n---\n\n{contract_text}",
                }
            ],
        ) as stream:
            response = stream.get_final_message()
    except anthropic.APIError as e:
        raise HTTPException(status_code=502, detail=f"Claude API error: {e}")

    # Extract text content from response
    review_text = ""
    for block in response.content:
        if block.type == "text":
            review_text += block.text

    return JSONResponse({"review": review_text})

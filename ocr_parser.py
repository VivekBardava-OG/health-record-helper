from pathlib import Path
from typing import Optional
import easyocr
import ollama
import pdfplumber
from pydantic import BaseModel, Field

DEFAULT_MODEL = "thiagomoraes/medgemma-1.5-4b-it:Q4_K_M"

_OCR_READER = None


def _get_ocr_reader() -> easyocr.Reader:
    global _OCR_READER
    if _OCR_READER is None:
        _OCR_READER = easyocr.Reader(["en"], gpu=False)
    return _OCR_READER


class ReportMetadata(BaseModel):
    report_date: str = Field(
        description="Date of the report in YYYY-MM-DD format. Use 'Unknown' if not found."
    )
    report_type: str = Field(
        description="Type of medical document, e.g., Blood Test, Prescription, X-Ray, Discharge Summary."
    )
    doctor_name: str = Field(
        description="Doctor or clinic/lab name if mentioned, otherwise 'Unknown'."
    )
    summary: str = Field(
        description="Concise 1-2 line clinical summary of key values, diagnosis, or prescribed medicines."
    )
    fbs: Optional[float] = Field(
        default=None, description="Fasting Blood Sugar/Glucose in mg/dL if present, else null."
    )
    hba1c: Optional[float] = Field(
        default=None, description="HbA1c percentage value if present, else null."
    )
    bp_sys: Optional[int] = Field(
        default=None, description="Systolic Blood Pressure (top number) if present, else null."
    )
    bp_dia: Optional[int] = Field(
        default=None, description="Diastolic Blood Pressure (bottom number) if present, else null."
    )


def extract_text(file_path: str, model_name: str = DEFAULT_MODEL) -> str:
    """Extract raw text locally from a PDF (pdfplumber) or Image (EasyOCR on CPU)."""
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext == ".pdf":
        pages_text = []
        with pdfplumber.open(path) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                if text.strip():
                    pages_text.append(f"--- Page {i} ---\n{text.strip()}")
        return "\n\n".join(pages_text).strip()

    elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
        reader = _get_ocr_reader()
        lines = reader.readtext(str(path), detail=0, paragraph=True)
        return "\n".join(lines).strip()

    else:
        raise ValueError(f"Unsupported file format: {ext}")


def parse_metadata(raw_text: str, model_name: str = DEFAULT_MODEL) -> dict:
    """Extract structured metadata + Sugar/BP vitals using local MedGemma 1.5 4B."""
    if not raw_text or not raw_text.strip():
        return {
            "report_date": "Unknown",
            "report_type": "Unknown",
            "doctor_name": "Unknown",
            "summary": "No readable text found in document.",
            "fbs": None,
            "hba1c": None,
            "bp_sys": None,
            "bp_dia": None,
        }

    prompt = (
        "Extract structured metadata and numeric vitals (fbs, hba1c, bp_sys, bp_dia) "
        "from the medical report below. Convert dates to YYYY-MM-DD if possible.\n\n"
        f"REPORT TEXT:\n{raw_text[:3500]}"
    )

    try:
        response = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            format=ReportMetadata.model_json_schema(),
            options={"temperature": 0.0, "num_ctx": 4096},
        )
        parsed = ReportMetadata.model_validate_json(response["message"]["content"])
        return parsed.model_dump()
    except Exception:
        return {
            "report_date": "Unknown",
            "report_type": "Medical Report",
            "doctor_name": "Unknown",
            "summary": raw_text[:200].replace("\n", " ") + "...",
            "fbs": None,
            "hba1c": None,
            "bp_sys": None,
            "bp_dia": None,
        }
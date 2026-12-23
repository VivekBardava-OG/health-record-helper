from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from db_manager import search_chroma

DEFAULT_MODEL = "thiagomoraes/medgemma-1.5-4b-it:Q4_K_M"


def _get_llm(model_name: str) -> ChatOllama:
    return ChatOllama(
        model=model_name,
        temperature=0.1,
        num_ctx=4096,
    )


def generate_clinical_summary(
    profile: dict, timeline_records: list[dict], model_name: str = DEFAULT_MODEL
) -> str:
    """Agent 2: Arrange history and create a 1-page clinical summary with source citations."""
    if not timeline_records:
        return "No medical records found for this patient yet."

    records_text = "\n\n".join(
        f"[{r['report_date']}] {r['report_type']} (Doctor/Lab: {r['doctor_name']} | File: {r['file_name']})\n"
        f"Summary: {r['summary']}\n"
        f"Details: {(r.get('raw_text') or '')[:500]}"
        for r in timeline_records[-10:]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a clinical assistant helping a doctor quickly review a patient's history. "
                "Be concise, factual, and cite the report date/file name for each finding. "
                "Never invent values or prescribe treatments.",
            ),
            (
                "human",
                "Patient Profile:\n"
                "- Name: {name} | ID: {pid} | Blood Group: {blood}\n"
                "- Known Allergies: {allergies}\n"
                "- Current Medications: {meds}\n\n"
                "Chronological Reports:\n{records}\n\n"
                "Write a clean 1-page summary with these sections:\n"
                "1. **Illnesses & Active Conditions**\n"
                "2. **Current Medicines & Allergies**\n"
                "3. **Recent Lab Changes & Operations/Visits (with source dates)**\n"
                "4. **Points for Doctor Attention**\n\n"
                "End with: '*Note: AI helper only. The doctor makes the final clinical decision.*'",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke(
        {
            "name": profile.get("patient_name", ""),
            "pid": profile.get("patient_id", ""),
            "blood": profile.get("blood_group", "Unknown"),
            "allergies": profile.get("allergies", "None"),
            "meds": profile.get("current_meds", "None"),
            "records": records_text,
        }
    )
    return res.content


def check_medicine_safety(
    profile: dict,
    timeline_records: list[dict],
    proposed_meds: str,
    model_name: str = DEFAULT_MODEL,
) -> str:
    """Agent 3: Check for drug clashes, duplicate medicines, or allergy conflicts."""
    recent_context = "\n".join(
        f"[{r['report_date']}] {r['report_type']}: {r['summary']}"
        for r in timeline_records[-5:]
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a medication safety checker assisting a doctor. "
                "Check strictly for: (1) Allergy conflicts, (2) Duplicate medicines, "
                "(3) Drug-drug interactions. Be clear and concise. The doctor makes the final decision.",
            ),
            (
                "human",
                "Patient Allergies: {allergies}\n"
                "Current Medications: {current_meds}\n"
                "Recent History:\n{history}\n\n"
                "New / Proposed Medications to Check: {proposed}\n\n"
                "Provide a structured safety check with ⚠️ Warnings (if any) or ✅ No obvious conflicts found.",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke(
        {
            "allergies": profile.get("allergies", "None reported"),
            "current_meds": profile.get("current_meds", "None reported"),
            "history": recent_context or "No prior reports.",
            "proposed": proposed_meds,
        }
    )
    return res.content


def answer_doctor_question(
    patient_id: str, question: str, model_name: str = DEFAULT_MODEL
) -> tuple[str, list[dict]]:
    """Agent 4: Answer doctor's question using ChromaDB RAG with report citations."""
    matches = search_chroma(patient_id=patient_id, query=question, k=4)
    if not matches:
        return (
            "I could not find any relevant records for this patient to answer that question.",
            [],
        )

    context_text = "\n\n".join(
        f"[Source {i} | Date: {m['metadata'].get('report_date')} | Type: {m['metadata'].get('report_type')} | File: {m['metadata'].get('file_name')}]\n"
        f"{m['text']}"
        for i, m in enumerate(matches, start=1)
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a medical record Q&A assistant. Answer using ONLY the provided "
                "patient report excerpts. Always cite the report date and file name.",
            ),
            (
                "human",
                "Patient Record Excerpts:\n{context}\n\nDoctor's Question: {question}",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke({"context": context_text, "question": question})
    return res.content, matches


def explain_for_patient(
    raw_text: str, language: str = "English", model_name: str = DEFAULT_MODEL
) -> str:
    """Patient Helper: Explain a confusing medical report in simple everyday words."""
    if not raw_text or not raw_text.strip():
        return "No readable text found in this report to explain."

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a friendly patient health helper. Explain medical reports in very simple, "
                "calm, everyday words in the requested language. Do not diagnose or change medicines; "
                "advise discussing results with their doctor.",
            ),
            (
                "human",
                "Language: {language}\n\n"
                "Explain what this medical report means in simple points:\n{report_text}",
            ),
        ]
    )

    chain = prompt | _get_llm(model_name)
    res = chain.invoke({"language": language, "report_text": raw_text[:2500]})
    return res.content
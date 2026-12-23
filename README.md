# 🩺 Smart Health Record Helper

> _An AI-powered, privacy-first medical story aggregator that turns a messy bag of paper reports into a structured, consent-gated health record—so doctors can understand a patient's full history in seconds and treat them more safely._

Built **100% locally** using **MedGemma 1.5 4B** (optimized for a **6 GB VRAM GPU**), **EasyOCR**, **SQLite**, **ChromaDB**, **LangChain**, and **Streamlit**.

---

## ✨ Key Features

### 👤 Patient Portal (Health Locker)

- **Profile & ABHA Support:** Store patient name, ABHA Digital Health ID, blood group, known allergies, and current medications.
- **Photo & PDF Upload + Human Verification:** Upload phone photos of paper reports/prescriptions or PDFs. AI extracts text, dates, doctor names, and vitals—and lets the patient verify/edit before saving.
- **Plain-Language Helper:** Translates and explains complex medical reports into simple, everyday words in multiple Indian languages (English, Hindi, Marathi, Tamil, Telugu, Bengali).
- **Doctor Permissions & Privacy Audit Log:** Doctors **cannot** view any patient record unless the patient explicitly grants them permission. Patients can grant/revoke access anytime and see a timestamped log of who opened their records.
- **Emergency QR Card:** Generates a scannable QR code containing blood group, allergies, ABHA ID, and current medications.

### 👨‍⚕️ Doctor Portal (Consent-Gated Clinical Dashboard)

- **Privacy Guard:** Automatically blocks access unless the patient has granted consent to the logged-in Doctor ID.
- **1-Page Clinical Summary:** Generates a concise cheat sheet of illnesses, current medicines, allergies, recent lab changes, and source dates.
- **Chronological Timeline:** Displays all past reports and prescriptions sorted by date.
- **Health Graphs:** Tracks and plots Fasting Blood Sugar (FBS), HbA1c, and Blood Pressure (Systolic/Diastolic) trends over time.
- **Medicine & Allergy Safety Alerts:** Checks proposed new medicines against the patient's allergies, current medications, and recent history for clashes or duplicates.
- **Ask AI (RAG Q&A):** Doctors can ask natural-language questions (e.g., _"When did the blood sugar first go up?"_) and get answers grounded in cited report excerpts.

---

## 🤖 The 5 AI Helpers (Agents)

1. **Reader (`ocr_parser.py`):** Extracts text from PDFs (`pdfplumber`) and images (`EasyOCR` on CPU) and parses structured metadata + vitals with MedGemma + Pydantic.
2. **Organizer & Summarizer (`rag_agent.py`):** Arranges records chronologically and writes the 1-page clinical summary with source citations.
3. **Medicine Safety Checker (`rag_agent.py`):** Flags allergy conflicts, duplicate medicines, and potential drug interactions.
4. **Q&A & Patient Helper (`rag_agent.py`):** Powers ChromaDB RAG Q&A for doctors and plain-language report explanations for patients.
5. **Privacy Guard (`db_manager.py`):** Enforces doctor-patient consent checks and logs every record access in SQLite.

---

## 🛠️ Tech Stack (100% Local & 6 GB VRAM Friendly)

- **UI:** Streamlit
- **Local LLM:** Ollama — `thiagomoraes/medgemma-1.5-4b-it:Q4_K_M` (~3.3 GB VRAM, `num_ctx=4096`)
- **OCR & PDF Parsing:** EasyOCR (CPU mode, 0 GB VRAM) + `pdfplumber` + Pydantic
- **Databases:**
  - **SQLite (`health_records.db`):** Patient profiles, chronological timelines, vitals, consent permissions, and audit logs.
  - **ChromaDB (`./chroma_db`):** Vector store with default CPU ONNX embeddings (0 GB VRAM) for semantic RAG Q&A.
- **Orchestration:** LangChain (`langchain-core`, `langchain-ollama`, `langchain-text-splitters`)
- **Emergency Card:** `qrcode[pil]`

---

## 📁 Project Structure

```text
health-record-helper/
├── app.py              # Streamlit UI (Patient Portal + Doctor Portal)
├── ocr_parser.py       # PDF/Image extraction + MedGemma metadata/vitals parser
├── db_manager.py       # SQLite (profiles, timeline, consent, audit) + ChromaDB (RAG)
├── rag_agent.py        # MedGemma 1.5 4B summary, safety checker, Q&A & translator
├── requirements.txt    # Python dependencies
├── .gitignore
└── README.md
```

import sqlite3
from datetime import datetime
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

DB_PATH = "health_records.db"
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "patient_reports"


def init_db() -> None:
    """Initialize SQLite tables for patients, reports, consents, and audit logs."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS patients (
            patient_id TEXT PRIMARY KEY,
            patient_name TEXT NOT NULL,
            abha_id TEXT DEFAULT '',
            blood_group TEXT DEFAULT 'Unknown',
            allergies TEXT DEFAULT 'None reported',
            current_meds TEXT DEFAULT 'None reported'
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            patient_name TEXT,
            file_name TEXT NOT NULL,
            report_date TEXT,
            report_type TEXT,
            doctor_name TEXT,
            summary TEXT,
            raw_text TEXT,
            fbs REAL,
            hba1c REAL,
            bp_sys INTEGER,
            bp_dia INTEGER,
            created_at TEXT NOT NULL
        )
        """
    )

    # Safe migration if upgrading from earlier schema
    cursor.execute("PRAGMA table_info(reports)")
    existing_cols = {row[1] for row in cursor.fetchall()}
    for col, col_type in [
        ("fbs", "REAL"),
        ("hba1c", "REAL"),
        ("bp_sys", "INTEGER"),
        ("bp_dia", "INTEGER"),
    ]:
        if col not in existing_cols:
            cursor.execute(f"ALTER TABLE reports ADD COLUMN {col} {col_type}")

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS consents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            doctor_name TEXT NOT NULL,
            granted INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT NOT NULL,
            UNIQUE(patient_id, doctor_id)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT NOT NULL,
            doctor_id TEXT NOT NULL,
            action TEXT NOT NULL,
            timestamp TEXT NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()


# --- Patient Profile ---
def upsert_patient_profile(
    patient_id: str,
    patient_name: str,
    abha_id: str,
    blood_group: str,
    allergies: str,
    current_meds: str,
) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO patients (patient_id, patient_name, abha_id, blood_group, allergies, current_meds)
        VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(patient_id) DO UPDATE SET
            patient_name = excluded.patient_name,
            abha_id = excluded.abha_id,
            blood_group = excluded.blood_group,
            allergies = excluded.allergies,
            current_meds = excluded.current_meds
        """,
        (
            patient_id.strip(),
            patient_name.strip(),
            abha_id.strip(),
            blood_group.strip(),
            allergies.strip(),
            current_meds.strip(),
        ),
    )
    conn.commit()
    conn.close()


def get_patient_profile(patient_id: str) -> dict:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id.strip(),))
    row = cursor.fetchone()
    conn.close()
    if row:
        return dict(row)
    return {
        "patient_id": patient_id.strip(),
        "patient_name": patient_id.strip(),
        "abha_id": "",
        "blood_group": "Unknown",
        "allergies": "None reported",
        "current_meds": "None reported",
    }


def get_all_patients() -> list[str]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT patient_id FROM patients
        UNION
        SELECT patient_id FROM reports
        ORDER BY patient_id ASC
        """
    )
    patients = [row[0] for row in cursor.fetchall()]
    conn.close()
    return patients


# --- Privacy Guard (Consent & Audit) ---
def set_consent(patient_id: str, doctor_id: str, doctor_name: str, granted: bool) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO consents (patient_id, doctor_id, doctor_name, granted, updated_at)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT(patient_id, doctor_id) DO UPDATE SET
            doctor_name = excluded.doctor_name,
            granted = excluded.granted,
            updated_at = excluded.updated_at
        """,
        (
            patient_id.strip(),
            doctor_id.strip(),
            doctor_name.strip(),
            1 if granted else 0,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()


def check_consent(patient_id: str, doctor_id: str) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT granted FROM consents WHERE patient_id = ? AND doctor_id = ?",
        (patient_id.strip(), doctor_id.strip()),
    )
    row = cursor.fetchone()
    conn.close()
    return bool(row and row[0] == 1)


def get_patient_consents(patient_id: str) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT doctor_id, doctor_name, granted, updated_at FROM consents WHERE patient_id = ?",
        (patient_id.strip(),),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


def log_access(patient_id: str, doctor_id: str, action: str) -> None:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO audit_logs (patient_id, doctor_id, action, timestamp) VALUES (?, ?, ?, ?)",
        (
            patient_id.strip(),
            doctor_id.strip(),
            action,
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    conn.commit()
    conn.close()


def get_audit_logs(patient_id: str) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        "SELECT doctor_id, action, timestamp FROM audit_logs WHERE patient_id = ? ORDER BY id DESC LIMIT 50",
        (patient_id.strip(),),
    )
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


# --- Reports & Timeline ---
def save_report(
    patient_id: str,
    patient_name: str,
    file_name: str,
    metadata: dict,
    raw_text: str,
) -> int:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO reports (
            patient_id, patient_name, file_name, report_date,
            report_type, doctor_name, summary, raw_text,
            fbs, hba1c, bp_sys, bp_dia, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            patient_id.strip(),
            patient_name.strip() or patient_id.strip(),
            file_name,
            metadata.get("report_date", "Unknown"),
            metadata.get("report_type", "Medical Report"),
            metadata.get("doctor_name", "Unknown"),
            metadata.get("summary", ""),
            raw_text,
            metadata.get("fbs"),
            metadata.get("hba1c"),
            metadata.get("bp_sys"),
            metadata.get("bp_dia"),
            datetime.now().isoformat(timespec="seconds"),
        ),
    )
    report_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return report_id


def get_timeline(patient_id: str) -> list[dict]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute(
        """
        SELECT id, patient_id, patient_name, file_name, report_date,
               report_type, doctor_name, summary, raw_text,
               fbs, hba1c, bp_sys, bp_dia, created_at
        FROM reports
        WHERE patient_id = ?
        ORDER BY
            CASE WHEN report_date IS NULL OR report_date = 'Unknown' THEN 1 ELSE 0 END,
            report_date ASC,
            id ASC
        """,
        (patient_id.strip(),),
    )
    rows = [dict(row) for row in cursor.fetchall()]
    conn.close()
    return rows


# --- ChromaDB (RAG) ---
def _get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_or_create_collection(name=COLLECTION_NAME)


def add_to_chroma(
    report_id: int,
    patient_id: str,
    file_name: str,
    metadata: dict,
    raw_text: str,
) -> int:
    if not raw_text or not raw_text.strip():
        return 0

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = splitter.split_text(raw_text)
    if not chunks:
        return 0

    collection = _get_chroma_collection()
    ids = [f"rep_{report_id}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "patient_id": patient_id.strip(),
            "report_id": str(report_id),
            "file_name": file_name,
            "report_date": metadata.get("report_date", "Unknown"),
            "report_type": metadata.get("report_type", "Medical Report"),
            "doctor_name": metadata.get("doctor_name", "Unknown"),
        }
        for _ in chunks
    ]

    collection.upsert(documents=chunks, metadatas=metadatas, ids=ids)
    return len(chunks)


def sync_patient_to_chroma(patient_id: str) -> int:
    records = get_timeline(patient_id)
    total_chunks = 0
    for r in records:
        meta = {
            "report_date": r.get("report_date", "Unknown"),
            "report_type": r.get("report_type", "Medical Report"),
            "doctor_name": r.get("doctor_name", "Unknown"),
        }
        total_chunks += add_to_chroma(
            report_id=r["id"],
            patient_id=patient_id,
            file_name=r["file_name"],
            metadata=meta,
            raw_text=r.get("raw_text") or "",
        )
    return total_chunks


def search_chroma(patient_id: str, query: str, k: int = 4) -> list[dict]:
    pid = patient_id.strip()
    collection = _get_chroma_collection()

    existing = collection.get(where={"patient_id": pid})
    if not existing.get("ids"):
        sync_patient_to_chroma(pid)
        existing = collection.get(where={"patient_id": pid})

    total_docs = len(existing.get("ids", []))
    if total_docs == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(k, total_docs),
        where={"patient_id": pid},
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    return [{"text": doc, "metadata": meta} for doc, meta in zip(docs, metas)]
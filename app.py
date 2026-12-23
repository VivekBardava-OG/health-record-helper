import re
from io import BytesIO
from pathlib import Path
import pandas as pd
import qrcode
import streamlit as st

from db_manager import (
    add_to_chroma,
    check_consent,
    get_all_patients,
    get_audit_logs,
    get_patient_consents,
    get_patient_profile,
    get_timeline,
    init_db,
    log_access,
    save_report,
    set_consent,
    upsert_patient_profile,
)
from ocr_parser import DEFAULT_MODEL, extract_text, parse_metadata
from rag_agent import (
    answer_doctor_question,
    check_medicine_safety,
    explain_for_patient,
    generate_clinical_summary,
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def _safe_float(val: str):
    match = re.search(r"-?\d+(?:\.\d+)?", val or "")
    return float(match.group()) if match else None


def _safe_int(val: str):
    num = _safe_float(val)
    return int(round(num)) if num is not None else None


st.set_page_config(page_title="Smart Health Record Helper", page_icon="🩺", layout="wide")
init_db()

# --- Sidebar: Role & Model ---
st.sidebar.title("🩺 Smart Health Helper")
st.sidebar.caption("100% Local AI: MedGemma 1.5 4B (6 GB VRAM)")

role = st.sidebar.radio("Select Portal", ["👤 Patient Portal", "👨‍⚕️ Doctor Portal"])
model_name = st.sidebar.text_input("Ollama Model Tag", value=DEFAULT_MODEL)

existing_patients = get_all_patients()

# ==============================================================================
# PORTAL 1: PATIENT PORTAL
# ==============================================================================
if role == "👤 Patient Portal":
    st.sidebar.markdown("### Patient Login")
    if existing_patients:
        selected = st.sidebar.selectbox(
            "Select Patient ID", options=["-- New Patient --"] + existing_patients
        )
    else:
        selected = "-- New Patient --"

    if selected == "-- New Patient --":
        patient_id = st.sidebar.text_input("Patient ID", value="P001").strip() or "P001"
    else:
        patient_id = selected

    profile = get_patient_profile(patient_id)

    st.title("👤 Patient Health Locker")
    st.caption(f"Patient ID: `{patient_id}` | *Your records stay locked unless you grant permission.*")

    t_profile, t_upload, t_helper, t_consent, t_qr = st.tabs(
        [
            "🪪 My Profile",
            "📤 Upload & Verify Report",
            "🗣️ Plain-Language Helper",
            "🔐 Doctor Permissions & Audit",
            "🚨 Emergency QR Card",
        ]
    )

    # --- Tab 1: My Profile ---
    with t_profile:
        st.subheader("Patient Profile & ABHA Details")
        bg_options = ["Unknown", "A+", "A-", "B+", "B-", "O+", "O-", "AB+", "AB-"]
        current_bg = profile["blood_group"] if profile["blood_group"] in bg_options else "Unknown"

        with st.form("profile_form"):
            p_name = st.text_input("Full Name", value=profile["patient_name"])
            abha_id = st.text_input(
                "ABHA Health ID (Optional)",
                value=profile["abha_id"],
                placeholder="12-3456-7890-1234",
            )
            blood_group = st.selectbox("Blood Group", bg_options, index=bg_options.index(current_bg))
            allergies = st.text_area("Known Allergies", value=profile["allergies"])
            current_meds = st.text_area("Current Tablets / Medicines", value=profile["current_meds"])
            if st.form_submit_button("Save Profile", type="primary"):
                upsert_patient_profile(patient_id, p_name, abha_id, blood_group, allergies, current_meds)
                st.success("Patient profile saved!")
                st.rerun()

    # --- Tab 2: Upload & Human Verification ---
    with t_upload:
        st.subheader("Upload Paper Report Photo or PDF")
        uploaded_file = st.file_uploader(
            "Choose a lab report, prescription, or scan",
            type=["pdf", "png", "jpg", "jpeg", "webp"],
        )

        if uploaded_file is not None and st.button("1. Read Report with AI", type="primary"):
            file_path = UPLOAD_DIR / f"{patient_id}_{uploaded_file.name}"
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())

            try:
                with st.spinner("Reading document locally..."):
                    raw_text = extract_text(str(file_path), model_name=model_name)
                with st.spinner("Extracting date, doctor & vitals with MedGemma..."):
                    meta = parse_metadata(raw_text, model_name=model_name)

                st.session_state["pending_upload"] = {
                    "patient_id": patient_id,
                    "file_name": uploaded_file.name,
                    "raw_text": raw_text,
                    "meta": meta,
                }
            except Exception as exc:
                st.error(f"Could not read file: {exc}")

        pending = st.session_state.get("pending_upload")
        if pending and pending.get("patient_id") == patient_id:
            meta = pending["meta"]
            if not pending["raw_text"].strip():
                st.warning("No selectable text found (scanned PDF?). You can paste/type the text below.")
            else:
                st.info("Please verify or correct the extracted details before saving:")

            with st.form("verify_report_form"):
                v_date = st.text_input("Report Date (YYYY-MM-DD)", value=str(meta.get("report_date", "Unknown")))
                v_type = st.text_input("Report Type", value=str(meta.get("report_type", "Medical Report")))
                v_doc = st.text_input("Doctor / Lab", value=str(meta.get("doctor_name", "Unknown")))
                v_sum = st.text_area("Summary", value=str(meta.get("summary", "")))
                v_raw = st.text_area("Extracted Report Text (Editable)", value=pending["raw_text"], height=150)

                c1, c2, c3, c4 = st.columns(4)
                v_fbs = c1.text_input("Fasting Sugar (mg/dL)", value="" if meta.get("fbs") is None else str(meta["fbs"]))
                v_hba1c = c2.text_input("HbA1c (%)", value="" if meta.get("hba1c") is None else str(meta["hba1c"]))
                v_sys = c3.text_input("BP Systolic", value="" if meta.get("bp_sys") is None else str(meta["bp_sys"]))
                v_dia = c4.text_input("BP Diastolic", value="" if meta.get("bp_dia") is None else str(meta["bp_dia"]))

                if st.form_submit_button("2. Confirm & Save to My Locker", type="primary"):
                    verified_meta = {
                        "report_date": v_date.strip() or "Unknown",
                        "report_type": v_type.strip() or "Medical Report",
                        "doctor_name": v_doc.strip() or "Unknown",
                        "summary": v_sum.strip(),
                        "fbs": _safe_float(v_fbs),
                        "hba1c": _safe_float(v_hba1c),
                        "bp_sys": _safe_int(v_sys),
                        "bp_dia": _safe_int(v_dia),
                    }
                    rep_id = save_report(
                        patient_id, profile["patient_name"], pending["file_name"], verified_meta, v_raw
                    )
                    chunks = add_to_chroma(
                        rep_id, patient_id, pending["file_name"], verified_meta, v_raw
                    )
                    del st.session_state["pending_upload"]
                    st.success(f"Saved Report #{rep_id} ({chunks} searchable chunks indexed)!")

    # --- Tab 3: Plain-Language Helper ---
    with t_helper:
        st.subheader("Understand Your Reports in Simple Words")
        records = get_timeline(patient_id)
        if not records:
            st.info("Upload a report first.")
        else:
            choice = st.selectbox(
                "Choose a report",
                options=range(len(records)),
                format_func=lambda i: f"[{records[i]['report_date']}] {records[i]['report_type']} — {records[i]['file_name']}",
            )
            lang = st.selectbox("Choose Language", ["English", "Hindi", "Marathi", "Tamil", "Telugu", "Bengali"])
            if st.button("Explain in Simple Words", type="primary"):
                with st.spinner(f"Translating & simplifying into {lang}..."):
                    explanation = explain_for_patient(records[choice].get("raw_text") or "", lang, model_name)
                st.markdown(explanation)

    # --- Tab 4: Consent & Audit Log ---
    with t_consent:
        st.subheader("Grant or Revoke Doctor Access")
        with st.form("consent_form"):
            doc_id = st.text_input("Doctor ID", value="DR001")
            doc_name = st.text_input("Doctor Name", value="Dr. A. Sharma")
            action_choice = st.radio("Permission", ["Grant Access", "Revoke Access"], horizontal=True)
            if st.form_submit_button("Update Permission", type="primary"):
                set_consent(patient_id, doc_id, doc_name, granted=(action_choice == "Grant Access"))
                st.success(f"Updated permission for {doc_id} ({doc_name}): {action_choice}")

        st.markdown("### Current Doctor Permissions")
        consents = get_patient_consents(patient_id)
        if consents:
            cdf = pd.DataFrame(consents)
            cdf["granted"] = cdf["granted"].map({1: "✅ Granted", 0: "❌ Revoked"})
            st.dataframe(cdf, use_container_width=True, hide_index=True)
        else:
            st.info("No doctors have been granted access yet.")

        st.markdown("### Privacy Audit Log (Who Opened Your Records)")
        logs = get_audit_logs(patient_id)
        if logs:
            st.dataframe(pd.DataFrame(logs), use_container_width=True, hide_index=True)
        else:
            st.info("No doctor has accessed your records yet.")

    # --- Tab 5: Emergency QR Card ---
    with t_qr:
        st.subheader("Emergency Medical QR Card")
        qr_payload = (
            f"EMERGENCY HEALTH CARD\n"
            f"Patient: {profile['patient_name']} ({patient_id})\n"
            f"ABHA: {profile['abha_id'] or 'N/A'}\n"
            f"Blood Group: {profile['blood_group']}\n"
            f"Allergies: {profile['allergies']}\n"
            f"Current Meds: {profile['current_meds']}"
        )
        img = qrcode.make(qr_payload)
        buf = BytesIO()
        img.save(buf, format="PNG")
        col1, col2 = st.columns([1, 2])
        col1.image(buf.getvalue(), caption="Scan in Emergency", width=220)
        col2.code(qr_payload)


# ==============================================================================
# PORTAL 2: DOCTOR PORTAL (Consent-Gated)
# ==============================================================================
else:
    st.sidebar.markdown("### Doctor Login")
    doctor_id = st.sidebar.text_input("Your Doctor ID", value="DR001").strip() or "DR001"

    if existing_patients:
        patient_id = st.sidebar.selectbox("Select Patient ID", options=existing_patients)
    else:
        patient_id = st.sidebar.text_input("Patient ID", value="P001").strip() or "P001"

    st.title("👨‍⚕️ Doctor Clinical Dashboard")
    st.markdown(
        f"**Doctor:** `{doctor_id}` | **Patient:** `{patient_id}` | **Model:** `{model_name}`  \n"
        "*AI only helps. The doctor always makes the final clinical decision.*"
    )

    # Privacy Guard Check (Agent 5)
    has_permission = check_consent(patient_id, doctor_id)

    if not has_permission:
        st.error(
            f"🔒 **Access Denied:** Patient `{patient_id}` has **not** granted permission to `{doctor_id}`."
        )
        st.info(
            "Ask the patient to open **Patient Portal → 🔐 Doctor Permissions & Audit** "
            f"and grant access to `{doctor_id}`."
        )
        st.stop()

    audit_key = f"logged_{patient_id}_{doctor_id}"
    if not st.session_state.get(audit_key):
        log_access(patient_id, doctor_id, "Viewed patient medical records")
        st.session_state[audit_key] = True

    profile = get_patient_profile(patient_id)
    records = get_timeline(patient_id)

    st.success(f"🔓 Consent verified for `{doctor_id}` — Access logged.")

    d_summary, d_timeline, d_graphs, d_safety, d_qa = st.tabs(
        [
            "📋 1-Page Summary",
            "📅 Timeline",
            "📈 Health Graphs",
            "⚠️ Medicine Safety Alerts",
            "💬 Ask AI (RAG)",
        ]
    )

    # --- Tab 1: 1-Page Summary ---
    with d_summary:
        st.subheader(f"1-Page Clinical Summary — {profile['patient_name']} ({patient_id})")
        c1, c2, c3 = st.columns(3)
        c1.metric("Blood Group", profile["blood_group"])
        c2.metric("Allergies", profile["allergies"])
        c3.metric("Total Reports", len(records))

        if not records:
            st.info("No reports uploaded by this patient yet.")
        elif st.button("Generate 1-Page Summary", type="primary"):
            with st.spinner("MedGemma 1.5 4B is summarizing chronological history..."):
                summary_md = generate_clinical_summary(profile, records, model_name)
            st.markdown(summary_md)

    # --- Tab 2: Timeline ---
    with d_timeline:
        st.subheader("Chronological History")
        if not records:
            st.info("No reports available.")
        else:
            df = pd.DataFrame(records)[
                ["report_date", "report_type", "doctor_name", "summary", "file_name"]
            ]
            df.columns = ["Date", "Report Type", "Doctor / Lab", "Summary", "File"]
            st.dataframe(df, use_container_width=True, hide_index=True)

            for r in records:
                with st.expander(f"[{r['report_date']}] {r['report_type']} — {r['file_name']}"):
                    st.write(f"**Doctor / Lab:** {r['doctor_name']}")
                    st.write(f"**Summary:** {r['summary']}")
                    st.text(r.get("raw_text") or "")

    # --- Tab 3: Health Graphs ---
    with d_graphs:
        st.subheader("Blood Sugar & Blood Pressure Trends")
        if not records:
            st.info("No reports available.")
        else:
            vdf = pd.DataFrame(records)[["report_date", "fbs", "hba1c", "bp_sys", "bp_dia"]]
            vdf = vdf[vdf["report_date"].notna() & (vdf["report_date"] != "Unknown")].copy()
            for col in ["fbs", "hba1c", "bp_sys", "bp_dia"]:
                vdf[col] = pd.to_numeric(vdf[col], errors="coerce")

            if not vdf.empty:
                vdf = vdf.groupby("report_date", as_index=True).mean().sort_index()

            sugar_df = vdf[["fbs", "hba1c"]].dropna(how="all") if not vdf.empty else pd.DataFrame()
            bp_df = vdf[["bp_sys", "bp_dia"]].dropna(how="all") if not vdf.empty else pd.DataFrame()

            if not sugar_df.empty:
                st.markdown("**Blood Sugar (FBS & HbA1c)**")
                st.line_chart(sugar_df)
            else:
                st.info("No numeric Sugar (FBS / HbA1c) values recorded yet.")

            if not bp_df.empty:
                st.markdown("**Blood Pressure (Systolic / Diastolic)**")
                st.line_chart(bp_df)
            else:
                st.info("No numeric Blood Pressure values recorded yet.")

    # --- Tab 4: Medicine Safety Alerts ---
    with d_safety:
        st.subheader("Medicine & Allergy Safety Checker")
        st.write(f"**Known Allergies:** `{profile['allergies']}`")
        st.write(f"**Current Medicines:** `{profile['current_meds']}`")
        proposed = st.text_input(
            "Enter new medicine(s) you plan to prescribe",
            placeholder="e.g., Amoxicillin 500mg, Metformin 500mg",
        )
        if st.button("Check Safety", type="primary") and proposed.strip():
            with st.spinner("Checking for clashes, duplicates & allergies..."):
                alert_md = check_medicine_safety(profile, records, proposed, model_name)
            st.markdown(alert_md)

    # --- Tab 5: Ask AI (RAG Q&A) ---
    with d_qa:
        st.subheader(f"Ask Questions About {patient_id}")
        question = st.text_input(
            "Example: When did the blood sugar first go high? What medicines were given?"
        )
        if st.button("Ask MedGemma", type="primary") and question.strip():
            with st.spinner("Searching ChromaDB & generating cited answer..."):
                answer, sources = answer_doctor_question(patient_id, question, model_name)
            st.markdown("### Answer")
            st.markdown(answer)
            if sources:
                with st.expander("Cited Report Excerpts"):
                    for i, src in enumerate(sources, start=1):
                        meta = src["metadata"]
                        st.markdown(
                            f"**Source {i}:** `{meta.get('report_date')}` | "
                            f"`{meta.get('report_type')}` | `{meta.get('file_name')}`"
                        )
                        st.caption(src["text"])
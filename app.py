import hashlib
import io
import time
from datetime import datetime, date
import soundfile as sf
import streamlit as st

from config import ARM_CONFIG, CONFIDENCE_THRESHOLD, COSINE_SIM_THRESHOLD
from github_db import GitHubPrivateDB
from questionnaires import render_demographics_form, render_clinical_questionnaires
from canonical_stimuli import CanonicalStimuliProvider
from inference_engine import AMTSoftEnsembleEvaluator, CloudWhisperTranscriber, ClinicalNLPAnalyzer
from protocols import build_session_trials, evaluate_response_clinical

st.set_page_config(
    page_title="Studio Training Memoria Autobiografica",
    page_icon="🧠",
    layout="centered",
)


# ==========================================
# CARICAMENTO SERVIZI E SECRETS
# ==========================================
@st.cache_resource(show_spinner="Connessione al database di ricerca...")
def get_db() -> GitHubPrivateDB:
    return GitHubPrivateDB(
        token=st.secrets["GITHUB_TOKEN"],
        repo_full_name=st.secrets["GITHUB_DB_REPO"],
        branch=st.secrets.get("GITHUB_DB_BRANCH", "main"),
    )


@st.cache_resource(show_spinner=False)
def get_ai_engines():
    prog = st.progress(0.0, text="Inizializzazione modelli linguistici (primo avvio)...")
    try:
        def _on_fold(idx: int, total: int):
            prog.progress(
                (idx - 1) / total,
                text=f"Caricamento modello linguistico: Fold {idx} di {total}...",
            )

        evaluator = AMTSoftEnsembleEvaluator(
            hf_repo_id=st.secrets["HF_MODEL_REPO"],
            hf_token=st.secrets["HF_TOKEN"],
            confidence_threshold=CONFIDENCE_THRESHOLD,
            progress_callback=_on_fold,
        )
        prog.progress(0.92, text="Caricamento analizzatore linguistico italiano...")
        analyzer = ClinicalNLPAnalyzer(anew_csv_path="ANEW_ita.csv")
        whisper_provider = st.secrets.get("WHISPER_PROVIDER", "groq")
        whisper_key = st.secrets.get("GROQ_API_KEY") or st.secrets.get("OPENAI_API_KEY", "")
        transcriber = CloudWhisperTranscriber(api_key=whisper_key, provider=whisper_provider) if whisper_key else None
    finally:
        prog.empty()
    return evaluator, analyzer, transcriber


@st.cache_data
def get_stimuli_provider() -> CanonicalStimuliProvider:
    return CanonicalStimuliProvider("ANEW_ita.csv")


# ==========================================
# INIZIALIZZAZIONE STATO APPLICAZIONE
# ==========================================
INIT_STATE = {
    "stage": "WELCOME",  # WELCOME -> DEMOGRAPHICS -> PRE_Q -> BRIEFING -> TRAINING -> SESSION_DONE -> POST_Q -> COMPLETED
    "temp_demographics": None,
    "profile": None,
    "just_enrolled": False,
    "trials": [],
    "current_trial_idx": 0,
    "attempt_num": 1,
    "memory_slot": 1,
    "memory_1_core_text": "",
    "pre_elaboration_text": "",
    "pre_elaboration_prob_spec": None,
    "pre_elaboration_ner_total": None,
    "is_clarification_step": False,
    "is_elaboration_step": False,
    "last_feedback": None,
    "session_logs": [],
    "draft_text": "",
    "raw_whisper_transcript": "",
    "last_transcribed_audio_hash": "",
    "current_audio_duration": None,
    "session_start_time": None,
    "step_start_time": None,
    "step_start_iso": "",
}
for k, v in INIT_STATE.items():
    if k not in st.session_state:
        st.session_state[k] = v


def prepare_training_session(profile: dict):
    next_session_num = int(profile["completed_sessions"]) + 1
    stim_provider = get_stimuli_provider()
    stimuli = stim_provider.get_session_stimuli(profile["protocol"], next_session_num)
    st.session_state.trials = build_session_trials(profile["protocol"], next_session_num, stimuli)
    st.session_state.current_trial_idx = 0
    st.session_state.attempt_num = 1
    st.session_state.memory_slot = 1
    st.session_state.memory_1_core_text = ""
    st.session_state.pre_elaboration_text = ""
    st.session_state.pre_elaboration_prob_spec = None
    st.session_state.pre_elaboration_ner_total = None
    st.session_state.is_clarification_step = False
    st.session_state.is_elaboration_step = False
    st.session_state.last_feedback = None
    st.session_state.session_logs = []
    st.session_state.draft_text = ""
    st.session_state.raw_whisper_transcript = ""
    st.session_state.last_transcribed_audio_hash = ""
    st.session_state.current_audio_duration = None
    st.session_state.session_start_time = None
    st.session_state.step_start_time = None


db = get_db()

# ==========================================
# SCHERMATA 1: BENVENUTO / RICONOSCIMENTO SOGGETTO
# ==========================================
if st.session_state.stage == "WELCOME":
    st.title("🧠 Studio sul Training della Memoria Autobiografica")
    st.markdown("Benvenuto/a nella piattaforma di ricerca. Per iniziare, indica se hai già effettuato la registrazione.")

    has_participated = st.radio(
        "Hai già partecipato a questo studio e possiedi un codice partecipante (es. `PT-001-A`)?",
        ["No, è la mia prima volta", "Sì, ho già il mio codice partecipante"],
        index=0,
    )

    if has_participated.startswith("Sì"):
        code_in = st.text_input("Inserisci il tuo Codice Partecipante (es. PT-001-A):").strip().upper()
        if st.button("Accedi con il mio Codice ➡️", type="primary"):
            if not code_in:
                st.warning("Inserisci il codice prima di procedere.")
            else:
                with st.spinner("Verifica codice nel database..."):
                    prof = db.get_participant_profile(code_in)
                if prof is None:
                    st.error("Codice non trovato. Verifica di averlo scritto correttamente (inclusi i trattini, es. PT-001-A).")
                else:
                    st.session_state.profile = prof
                    st.session_state.just_enrolled = False
                    if prof["status"] == "COMPLETED":
                        st.session_state.stage = "COMPLETED"
                    elif prof["status"] == "AWAITING_POST" and prof["arm"] != "C":
                        st.session_state.stage = "POST_Q"
                    else:
                        st.session_state.stage = "BRIEFING"
                    st.rerun()
    else:
        st.info("Al primo accesso ti verranno chieste alcune informazioni generali e la compilazione di tre questionari iniziali. Al termine riceverai il tuo **codice personale**.")
        if st.button("Inizia Nuova Registrazione ➡️", type="primary"):
            st.session_state.stage = "DEMOGRAPHICS"
            st.rerun()


# ==========================================
# SCHERMATA 2A: DATI DEMOGRAFICI (NUOVO SOGGETTO)
# ==========================================
elif st.session_state.stage == "DEMOGRAPHICS":
    demo_data = render_demographics_form()
    if demo_data is not None:
        st.session_state.temp_demographics = demo_data
        st.session_state.stage = "PRE_Q"
        st.rerun()


# ==========================================
# SCHERMATA 2B: QUESTIONARI INIZIALI T0 & ASSEGNAZIONE CODICE
# ==========================================
elif st.session_state.stage == "PRE_Q":
    pre_scores = render_clinical_questionnaires(phase_label="T0_PRE")
    if pre_scores is not None:
        with st.spinner("Registrazione e assegnazione del tuo codice partecipante in corso..."):
            profile = db.register_new_participant(st.session_state.temp_demographics, pre_scores)
        st.session_state.profile = profile
        st.session_state.just_enrolled = True
        st.session_state.stage = "BRIEFING"
        st.rerun()


# ==========================================
# SCHERMATA 3: BRIEFING & DASHBOARD PARTECIPANTE
# ==========================================
elif st.session_state.stage == "BRIEFING":
    prof = st.session_state.profile
    arm = prof["arm"]
    arm_meta = ARM_CONFIG[arm]

    st.title("📌 Riepilogo del Tuo Percorso")

    if st.session_state.just_enrolled:
        st.success("🎉 Registrazione completata! Conserva con cura il tuo **Codice Partecipante**: ti servirà per tutti i prossimi accessi.")

    with st.container(border=True):
        st.markdown(f"### Il tuo Codice Soggetto: **`{prof['participant_id']}`**")
        promemoria_txt = (
            f"STUDIO MEMORIA AUTOBIOGRAFICA\n"
            f"Codice Partecipante: {prof['participant_id']}\n"
            f"Programma: {arm_meta['name']}\n"
            f"Sessioni totali previste: {prof['total_sessions']}\n"
            f"Cadenza consigliata: {arm_meta['cadence_label']}\n"
            f"Durata indicativa: {arm_meta['estimated_duration_min']} min\n"
        )
        st.download_button(
            "💾 Scarica Promemoria con il tuo Codice (.txt)",
            data=promemoria_txt.encode("utf-8"),
            file_name=f"Codice_{prof['participant_id']}.txt",
            mime="text/plain",
        )

    with st.container(border=True):
        st.markdown(f"#### {arm_meta['name']}")
        st.markdown(f"**Scopo dell'attività:** {arm_meta['purpose']}")
        c1, c2, c3 = st.columns(3)
        c1.metric("Durata sessione (min)", arm_meta["estimated_duration_min"])
        c2.metric("Sessioni totali", prof["total_sessions"])
        if arm != "C":
            next_s = int(prof["completed_sessions"]) + 1
            c3.metric("Sessione Corrente", f"{next_s} di {prof['total_sessions']}")
        else:
            c3.metric("Data indicativa T1", prof.get("next_indicative_date", ""))

        st.caption(f"📅 **Frequenza di accesso indicativa:** {arm_meta['cadence_label']}")
        if prof.get("last_session_date"):
            st.caption(
                f"Ultima sessione svolta il `{prof['last_session_date']}` — "
                f"Appuntamento indicativo suggerito: `{prof.get('next_indicative_date')}` (non vincolante)."
            )

    if arm == "C":
        today_iso = date.today().isoformat()
        due_iso = prof.get("next_indicative_date", today_iso)
        if today_iso < due_iso:
            st.info(f"⏳ Il tuo appuntamento indicativo per i questionari conclusivi è previsto a partire dal **{due_iso}**.")
        if st.button("📝 Compila Questionari Conclusivi (Fine Periodo di Monitoraggio)", type="primary"):
            st.session_state.stage = "POST_Q"
            st.rerun()
    else:
        if st.button("▶️ Start — Inizia la Sessione Corrente", type="primary"):
            prepare_training_session(prof)
            st.session_state.stage = "TRAINING"
            st.rerun()


# ==========================================
# SCHERMATA 4: INTERFACCIA DI STIMOLAZIONE
# ==========================================
elif st.session_state.stage == "TRAINING":
    prof = st.session_state.profile
    current_session_num = int(prof["completed_sessions"]) + 1
    trials = st.session_state.trials
    idx = st.session_state.current_trial_idx

    # Fine delle parole stimolo della sessione -> Salvataggio su GitHub Privato
    if idx >= len(trials):
        with st.spinner("Salvataggio dei dati della sessione sul database sicuro..."):
            updated_prof = db.save_training_session(prof, current_session_num, st.session_state.session_logs)
        st.session_state.profile = updated_prof
        if updated_prof["status"] == "AWAITING_POST":
            st.session_state.stage = "POST_Q"
        else:
            st.session_state.stage = "SESSION_DONE"
        st.rerun()

    evaluator, analyzer, transcriber = get_ai_engines()

    if st.session_state.session_start_time is None:
        st.session_state.session_start_time = time.time()
    if st.session_state.step_start_time is None:
        st.session_state.step_start_time = time.time()
        st.session_state.step_start_iso = datetime.now().isoformat(timespec="seconds")

    current_trial = trials[idx]
    st.caption(f"Codice: `{prof['participant_id']}` | Sessione {current_session_num} di {prof['total_sessions']}")
    st.progress(idx / len(trials), text=f"Parola guida {idx + 1} di {len(trials)}")

    with st.container(border=True):
        st.caption(f"Tentativo {st.session_state.attempt_num}/2")
        if current_trial.required_memories == 2:
            st.markdown(f"**Ricordo richiesto per questa parola:** `{st.session_state.memory_slot} di 2`")
        st.markdown(f"### {current_trial.instruction_title}")
        st.markdown(f"# 🎯 **{current_trial.word.upper()}**")
        st.markdown(current_trial.instruction_detail)

    if st.session_state.last_feedback:
        st.info(st.session_state.last_feedback)

    widget_suffix = (
        f"S{current_session_num}_{idx}_{st.session_state.memory_slot}_{st.session_state.attempt_num}_"
        f"{int(st.session_state.is_clarification_step)}_{int(st.session_state.is_elaboration_step)}"
    )
    txt_key = f"txt_{widget_suffix}"
    if txt_key not in st.session_state:
        st.session_state[txt_key] = st.session_state.draft_text

    if transcriber is not None:
        audio_val = st.audio_input("🎙️ Racconta a voce (trascrizione automatica al termine)", key=f"aud_{widget_suffix}")
        if audio_val is not None:
            audio_bytes = audio_val.getvalue()
            audio_hash = hashlib.md5(audio_bytes).hexdigest()
            if audio_bytes and audio_hash != st.session_state.last_transcribed_audio_hash:
                try:
                    info = sf.info(io.BytesIO(audio_bytes))
                    st.session_state.current_audio_duration = round(float(info.duration), 2)
                except Exception:
                    st.session_state.current_audio_duration = None

                with st.spinner("🎙️ Trascrizione vocale in corso..."):
                    transcript = transcriber.transcribe_bytes(audio_bytes)

                st.session_state.raw_whisper_transcript = transcript
                st.session_state.last_transcribed_audio_hash = audio_hash
                if (st.session_state.is_clarification_step or st.session_state.is_elaboration_step) and st.session_state[txt_key].strip():
                    updated_text = f"{st.session_state[txt_key].strip()} {transcript}"
                else:
                    updated_text = transcript
                st.session_state.draft_text = updated_text
                st.session_state[txt_key] = updated_text
                st.rerun()

    response_text = st.text_area(
        "✍️ Testo del tuo racconto (puoi scrivere qui o modificare la trascrizione vocale):",
        height=160,
        key=txt_key,
    )

    if st.button("📤 Invia Risposta", type="primary"):
        final_text = response_text.strip()
        if not final_text:
            st.warning("Scrivi o registra una risposta prima di inviare.")
            st.stop()

        now_ts = time.time()
        submit_iso = datetime.now().isoformat(timespec="seconds")
        resp_sec = round(now_ts - st.session_state.step_start_time, 2)
        cum_sec = round(now_ts - st.session_state.session_start_time, 2)

        raw_w = st.session_state.raw_whisper_transcript.strip()
        input_mode = (
            ("Vocale (Whisper)" if (final_text == raw_w or final_text.endswith(raw_w)) else "Vocale + Modifica")
            if raw_w else "Testuale"
        )

        if st.session_state.is_elaboration_step and st.session_state.pre_elaboration_text:
            text_for_analysis = final_text if final_text.startswith(st.session_state.pre_elaboration_text) else f"{st.session_state.pre_elaboration_text} {final_text}".strip()
        else:
            text_for_analysis = final_text

        with st.spinner("Analisi della risposta in corso..."):
            pred = evaluator.predict(text_for_analysis)
            today_str = date.today().isoformat()
            full_nlp = analyzer.analyze_text_full(
                text=text_for_analysis,
                session_date=today_str,
                pred_result=pred,
                cue_val=current_trial.anew_meta.get("M_Val"),
            )
            temp_info = full_nlp["temporal_info"]
            ner_info = full_nlp["ner_info"]
            emotion_info = full_nlp["emotion_info"]
            explanation_text = full_nlp["explanation_text"]

            ner_delta = (ner_info["ner_total_details"] - st.session_state.pre_elaboration_ner_total) if (st.session_state.is_elaboration_step and st.session_state.pre_elaboration_ner_total is not None) else None
            spec_delta = round(pred["probs"]["SPECIFICA"] - st.session_state.pre_elaboration_prob_spec, 4) if (st.session_state.is_elaboration_step and st.session_state.pre_elaboration_prob_spec is not None) else None

            sim_score = None
            if current_trial.required_memories == 2 and st.session_state.memory_slot == 2 and not st.session_state.is_elaboration_step and st.session_state.memory_1_core_text:
                sim_score = evaluator.compute_cosine_similarity(st.session_state.memory_1_core_text, final_text)

        outcome = evaluate_response_clinical(
            protocol=prof["protocol"],
            session_num=current_session_num,
            trial=current_trial,
            pred_result=pred,
            attempt_num=st.session_state.attempt_num,
            is_clarification_step=st.session_state.is_clarification_step,
            is_elaboration_step=st.session_state.is_elaboration_step,
            cosine_sim_with_mem1=sim_score,
            cosine_sim_threshold=COSINE_SIM_THRESHOLD,
            temporal_info=temp_info,
            ner_delta_details=ner_delta,
            specificity_delta=spec_delta,
            explanation_text=explanation_text,
        )

        st.session_state.session_logs.append({
            "participant_id": prof["participant_id"],
            "arm": prof["arm"],
            "protocol": prof["protocol"],
            "session_num": current_session_num,
            "session_date": today_str,
            "step_start_timestamp": st.session_state.step_start_iso,
            "submit_timestamp": submit_iso,
            "response_time_sec": resp_sec,
            "cumulative_session_time_sec": cum_sec,
            "audio_duration_sec": st.session_state.current_audio_duration,
            "input_mode": input_mode,
            "trial_num": current_trial.trial_index,
            "cue_word": current_trial.word,
            "valence_tag": current_trial.valence_tag,
            "cue_M_Val": current_trial.anew_meta.get("M_Val"),
            "target_type": current_trial.target_type,
            "memory_slot": st.session_state.memory_slot,
            "attempt_num": st.session_state.attempt_num,
            "is_clarification_step": st.session_state.is_clarification_step,
            "is_elaboration_step": st.session_state.is_elaboration_step,
            "extracted_date": temp_info["extracted_date"],
            "temporal_phrase": temp_info["matched_phrase"],
            "days_from_session": temp_info["days_diff"],
            "temporal_flag": temp_info["temporal_flag"],
            "dominant_tense": full_nlp["dominant_tense"],
            "ner_total_details": ner_info["ner_total_details"],
            "ner_delta_details": ner_delta,
            "ner_entities_summary": ner_info["ner_entities_summary"],
            "specificity_delta": spec_delta,
            "anew_matched_words": emotion_info["anew_matched_words"],
            "narrative_mean_val": emotion_info["narrative_mean_val"],
            "narrative_mean_aro": emotion_info["narrative_mean_aro"],
            "valence_shift_vs_cue": emotion_info["valence_shift_vs_cue"],
            "cosine_sim_mem1": sim_score,
            "raw_whisper_transcript": raw_w,
            "response_text": text_for_analysis,
            "predicted_label": pred["predicted_label"],
            "confidence": round(pred["confidence"], 4),
            "fold_agreement": pred["fold_agreement"],
            "prob_SPECIFICA": pred["probs"]["SPECIFICA"],
            "prob_ESTESA": pred["probs"]["ESTESA"],
            "prob_CATEGORICA": pred["probs"]["CATEGORICA"],
            "prob_SEMANTICA": pred["probs"]["ASSOCIAZIONE SEMANTICA"],
            "prob_OMISSIONE": pred["probs"]["OMISSIONE/ERRORE"],
            "clinical_status": outcome["status"],
            "review_flag": outcome["psychologist_flag"],
            "flag_reason": outcome["flag_reason"],
        })

        status = outcome["status"]
        st.session_state.step_start_time = None
        st.session_state.raw_whisper_transcript = ""
        st.session_state.last_transcribed_audio_hash = ""
        st.session_state.current_audio_duration = None

        if status == "NEED_CLARIFICATION":
            st.session_state.is_clarification_step = True
            st.session_state.draft_text = final_text
            st.session_state.last_feedback = outcome["feedback"]
        elif status == "NEED_ELABORATION":
            if st.session_state.memory_slot == 1:
                st.session_state.memory_1_core_text = final_text
            st.session_state.pre_elaboration_text = final_text
            st.session_state.pre_elaboration_prob_spec = pred["probs"]["SPECIFICA"]
            st.session_state.pre_elaboration_ner_total = ner_info["ner_total_details"]
            st.session_state.is_clarification_step = False
            st.session_state.is_elaboration_step = True
            st.session_state.draft_text = final_text
            st.session_state.last_feedback = outcome["feedback"]
        elif status in ["RETRY", "RETRY_DUPLICATE"]:
            st.session_state.attempt_num += 1
            st.session_state.is_clarification_step = False
            st.session_state.draft_text = ""
            st.session_state.last_feedback = outcome["feedback"]
        else:
            if not st.session_state.is_elaboration_step and st.session_state.memory_slot == 1:
                st.session_state.memory_1_core_text = text_for_analysis
            st.session_state.draft_text = ""
            st.session_state.pre_elaboration_text = ""
            st.session_state.is_clarification_step = False
            st.session_state.is_elaboration_step = False

            if current_trial.required_memories == 2 and st.session_state.memory_slot == 1:
                st.session_state.memory_slot = 2
                st.session_state.attempt_num = 1
                st.session_state.last_feedback = outcome["feedback"] + f"\n\n➡️ **Secondo ricordo ({current_trial.word.upper()}):** Racconta ora un secondo episodio specifico DIVERSO."
            else:
                st.session_state.current_trial_idx += 1
                st.session_state.memory_slot = 1
                st.session_state.attempt_num = 1
                st.session_state.memory_1_core_text = ""
                st.session_state.last_feedback = outcome["feedback"]

        st.rerun()


# ==========================================
# SCHERMATA 5A: FINE SESSIONE INTERMEDIA & APPUNTAMENTO INDICATIVO
# ==========================================
elif st.session_state.stage == "SESSION_DONE":
    prof = st.session_state.profile
    st.balloons()
    st.title("✅ Sessione Completata!")
    st.success(
        f"Hai completato la **Sessione {prof['completed_sessions']} di {prof['total_sessions']}**. "
        "I tuoi dati sono stati salvati correttamente."
    )
    with st.container(border=True):
        st.markdown(f"**Il tuo Codice Soggetto:** `{prof['participant_id']}`")
        st.markdown(f"📅 **Prossimo appuntamento indicativo:** `{prof['next_indicative_date']}` *(Sessione {prof['completed_sessions'] + 1} di {prof['total_sessions']})*")
        st.caption("La data indicata è un riferimento consigliato per mantenere il ritmo ottimale dell'allenamento, ma non è vincolante: potrai accedere anche prima o dopo usando il tuo codice.")


# ==========================================
# SCHERMATA 5B: ULTIMA SESSIONE CONCLUSA -> QUESTIONARI POST (T1)
# ==========================================
elif st.session_state.stage == "POST_Q":
    prof = st.session_state.profile
    st.title("🏁 Valutazione Conclusiva dello Studio")
    st.success(
        f"Complimenti `{prof['participant_id']}`! Hai completato tutte le sessioni previste dal tuo percorso. "
        "Per concludere lo studio, ti chiediamo di compilare un'ultima volta i tre questionari di autovalutazione."
    )
    post_scores = render_clinical_questionnaires(phase_label="T1_POST")
    if post_scores is not None:
        with st.spinner("Salvataggio dei questionari conclusivi..."):
            updated_prof = db.save_post_assessment(prof, post_scores)
        st.session_state.profile = updated_prof
        st.session_state.stage = "COMPLETED"
        st.rerun()


# ==========================================
# SCHERMATA 6: STUDIO COMPLETATO
# ==========================================
elif st.session_state.stage == "COMPLETED":
    prof = st.session_state.profile
    st.balloons()
    st.title("🎉 Percorso Completato!")
    st.success(
        f"Grazie di cuore per il tuo contributo alla ricerca! Il tuo percorso associato al codice **`{prof['participant_id']}`** "
        "è ufficialmente concluso e tutti i dati sono stati registrati."
    )

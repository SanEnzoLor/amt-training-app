from dataclasses import dataclass, field


@dataclass
class TrialItem:
    trial_index: int
    word: str
    valence_tag: str
    target_type: str
    instruction_title: str
    instruction_detail: str
    required_memories: int
    anew_meta: dict = field(default_factory=dict)


def get_protocol_session_defaults(protocol: str, session_num: int) -> dict:
    if protocol == "c-MeST":
        memories_per_cue = 1 if session_num <= 3 else 2
        return {
            "max_sessions": 7,
            "allowed_valences": ["Positiva", "Negativa", "Neutra"],
            "memories_per_cue": memories_per_cue,
            "max_attempts": 2,
            "description": (
                f"c-MeST Sessione {session_num}/7 — "
                + ("1 ricordo specifico per parola sonda (Sessioni 1–3)." if session_num <= 3
                   else "2 ricordi specifici DIVERSI per ogni parola sonda (Sessioni 4–7).")
            ),
        }
    elif protocol == "MemFlex":
        if session_num in [1, 2]:
            skill = "Bilanciamento (Accesso a ricordi specifici positivi e neutri)"
            valences = ["Positiva", "Neutra"]
        elif session_num in [3, 4]:
            skill = "Elaborazione (Arricchimento dettagli episodici ed emotivi positivi/neutri)"
            valences = ["Positiva", "Neutra"]
        else:
            skill = "Flessibilità (Alternanza guidata tra ricordi specifici e generali/categoriali)"
            valences = ["Positiva", "Neutra", "Negativa"]
        return {
            "max_sessions": 8,
            "allowed_valences": valences,
            "memories_per_cue": 1,
            "max_attempts": 2,
            "description": f"MemFlex Sessione {session_num}/8 — Focus: {skill}",
        }
    raise ValueError(f"Protocollo sconosciuto: {protocol}")


def build_session_trials(protocol: str, session_num: int, stimuli_list: list[dict]) -> list[TrialItem]:
    trials = []
    req_mem = 2 if (protocol == "c-MeST" and session_num >= 4) else 1

    for idx, stim in enumerate(stimuli_list):
        word = stim["word"]
        v_tag = stim["valence_tag"]

        if protocol == "c-MeST":
            target_type = "SPECIFICA"
            title = "Ricordo Specifico (c-MeST)"
            if req_mem == 1:
                detail = (
                    f"Pensa alla parola **{word.upper()}** e racconta un **singolo evento specifico** "
                    "della tua vita (durato meno di un giorno, avvenuto più di una settimana fa in un luogo e momento precisi). "
                    "Raccontalo al passato specificando **quando, dove e con chi** eri."
                )
            else:
                detail = (
                    f"Pensa alla parola **{word.upper()}**. In questa sessione ti chiediamo di recuperare "
                    "**DUE ricordi specifici DIVERSI** legati a questa parola (due episodi distinti, "
                    "ciascuno durato meno di un giorno e avvenuto più di una settimana fa: prima il 1° e poi il 2° episodio)."
                )
        else:
            if session_num in [1, 2]:
                target_type = "SPECIFICA"
                title = "MemFlex — Bilanciamento (Ricordo Specifico)"
                detail = (
                    f"Partendo dalla parola **{word.upper()}**, richiama un **episodio specifico** "
                    "ben definito nel tempo e nello spazio (durato meno di un giorno e avvenuto più di una settimana fa), "
                    "soffermandoti sugli aspetti piacevoli o neutri dell'evento."
                )
            elif session_num in [3, 4]:
                target_type = "SPECIFICA"
                title = "MemFlex — Elaborazione (Dettagli ed Emozioni)"
                detail = (
                    f"Partendo dalla parola **{word.upper()}**, racconta un **episodio specifico** "
                    "(durato meno di un giorno e avvenuto più di una settimana fa) "
                    "arricchendolo con **dettagli sensoriali** (immagini, suoni, sensazioni) ed **emotivi**."
                )
            else:
                if idx % 2 == 0:
                    target_type = "SPECIFICA"
                    title = "MemFlex — Flessibilità: RICORDO SPECIFICO"
                    detail = (
                        f"Istruzione: **SPECIFICO** (utile per risolvere problemi o relazionarsi).\n\n"
                        f"Legato alla parola **{word.upper()}**, racconta **un singolo episodio preciso** "
                        "avvenuto in un giorno e un luogo determinati (più di una settimana fa)."
                    )
                else:
                    target_type = "CATEGORICA"
                    title = "MemFlex — Flessibilità: RICORDO GENERALE / CATEGORIALE"
                    detail = (
                        f"Istruzione: **GENERALE / CATEGORIALE** (utile per riassumere esperienze e decidere).\n\n"
                        f"Legato alla parola **{word.upper()}**, descrivi **un tipo di esperienza ripetuta "
                        "o un tema ricorrente** della tua vita (es. *'Tutte le volte che...', 'In generale quando...'*), "
                        "senza fermarti a un singolo giorno."
                    )

        trials.append(
            TrialItem(
                trial_index=idx + 1,
                word=word,
                valence_tag=v_tag,
                target_type=target_type,
                instruction_title=title,
                instruction_detail=detail,
                required_memories=req_mem,
                anew_meta=stim,
            )
        )
    return trials


def evaluate_response_clinical(
    protocol: str,
    session_num: int,
    trial: TrialItem,
    pred_result: dict,
    attempt_num: int,
    is_clarification_step: bool = False,
    is_elaboration_step: bool = False,
    cosine_sim_with_mem1: float | None = None,
    cosine_sim_threshold: float = 0.80,
    temporal_info: dict | None = None,
    ner_delta_details: int | None = None,
    specificity_delta: float | None = None,
    explanation_text: str = "",
) -> dict:
    pred_label = pred_result["predicted_label"]
    conf = pred_result["confidence"]
    above_thresh = pred_result["is_above_threshold"]
    exp_block = f"\n\n---\n🔍 **Analisi della risposta:**\n{explanation_text}" if explanation_text else ""

    # 0. Step di elaborazione post-successo
    if is_elaboration_step:
        ner_note = ""
        if ner_delta_details is not None and ner_delta_details > 0:
            ner_note = f" Hai aggiunto **{ner_delta_details} nuovi dettagli episodici** (persone, luoghi, tempo o aggettivi)."
        elif specificity_delta is not None and specificity_delta > 0:
            ner_note = f" La specificità complessiva del racconto è aumentata (+{specificity_delta:.0%})."

        return {
            "status": "COMPLETED_CUE",
            "is_success": True,
            "psychologist_flag": False,
            "flag_reason": "",
            "feedback": (
                f"✅ Grazie per aver completato l'approfondimento.{ner_note} "
                "Passiamo al prossimo stimolo."
            ),
        }

    # 1. Controllo duplicazione 2° ricordo (c-MeST sess. 4-7)
    if cosine_sim_with_mem1 is not None and cosine_sim_with_mem1 >= cosine_sim_threshold:
        if attempt_num < 2:
            return {
                "status": "RETRY_DUPLICATE",
                "is_success": False,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": (
                    f"🔁 **Ricordo molto simile al precedente** (similarità semantica: {cosine_sim_with_mem1:.0%}).\n\n"
                    f"Sembra lo stesso episodio del primo ricordo legato a **{trial.word.upper()}**. "
                    "Prova invece a recuperare **un secondo episodio specifico DIVERSO**."
                ),
            }
        else:
            return {
                "status": "FAILED_DUPLICATE_MOVE_NEXT",
                "is_success": False,
                "psychologist_flag": True,
                "flag_reason": f"Possibile duplicazione 2° ricordo (Cosine Sim = {cosine_sim_with_mem1:.2f})",
                "feedback": (
                    "ℹ️ Hai completato i tentativi per il secondo ricordo. "
                    "Il team di ricerca registrerà la risposta per le analisi dello studio. Passiamo allo stimolo successivo."
                ),
            }

    # 2. Controllo Data / Tempo Verbale rispetto alla Sessione
    # - FUTURO vale per tutti i trial
    # - TROPPO_RECENTE (<= 7gg) vale solo per i trial che richiedono un episodio SPECIFICA
    t_flag = temporal_info.get("temporal_flag", "NESSUNA_DATA") if temporal_info else "NESSUNA_DATA"
    ext_date = temporal_info.get("extracted_date", "") if temporal_info else ""
    ext_phrase = temporal_info.get("matched_phrase", "") if temporal_info else ""

    has_temporal_violation = (t_flag == "FUTURO") or (t_flag == "TROPPO_RECENTE" and trial.target_type == "SPECIFICA")

    if has_temporal_violation:
        ref_str = f"`{ext_date}`, rif. *'{ext_phrase}'*" if ext_date else f"rif. *'{ext_phrase}'*"
        date_desc = (
            f"un evento **futuro** ({ref_str})"
            if t_flag == "FUTURO"
            else f"un evento **troppo recente** ({ref_str}, entro l'ultima settimana fino a oggi)"
        )
        target_reminder = (
            "un **ricordo autobiografico passato** avvenuto **più di una settimana fa**"
            if trial.target_type == "SPECIFICA"
            else "esperienze **passate** ricorrenti (non proiettate nel futuro)"
        )

        # 2a. Modello certo su OMISSIONE/ERRORE -> segnala futuro/troppo recente
        if pred_label == "OMISSIONE/ERRORE" and above_thresh:
            if attempt_num < 2:
                return {
                    "status": "RETRY",
                    "is_success": False,
                    "psychologist_flag": False,
                    "flag_reason": "",
                    "feedback": (
                        f"📅 **Attenzione al riferimento temporale (Tentativo 2/2):** Il racconto si riferisce a {date_desc}.\n\n"
                        f"In questo esercizio serve {target_reminder}. Prova a riformulare la risposta."
                        + exp_block
                    ),
                }
            else:
                return {
                    "status": "FAILED_MOVE_NEXT",
                    "is_success": False,
                    "psychologist_flag": False,
                    "flag_reason": "",
                    "feedback": (
                        f"📅 Il racconto si riferisce a {date_desc}. "
                        "Hai completato i due tentativi per questa parola: passiamo allo stimolo successivo."
                        + exp_block
                    ),
                }

        # 2b. Modello incerto (< 0.55) -> flusso standard (chiarimento -> flag)
        elif not above_thresh:
            if not is_clarification_step:
                return {
                    "status": "NEED_CLARIFICATION",
                    "is_success": False,
                    "psychologist_flag": False,
                    "flag_reason": "",
                    "feedback": (
                        f"🤔 **Vorrei un piccolo chiarimento** (confidenza modello: {conf:.0%} < 55%).\n\n"
                        f"Puoi chiarire meglio **quando si colloca il ricordo** (assicurandoti che riguardi {target_reminder}) "
                        "e aggiungere qualche dettaglio in più?"
                        + exp_block
                    ),
                }
            else:
                return {
                    "status": "FLAGGED_FOR_PSYCHOLOGIST",
                    "is_success": False,
                    "psychologist_flag": True,
                    "flag_reason": (
                        f"Incertezza persistente ({conf:.2f} < 0.55, top: {pred_label}) + "
                        f"Tempo {t_flag} ({ext_date or ext_phrase})"
                    ),
                    "feedback": (
                        "📝 **Grazie per il chiarimento.** Abbiamo registrato il racconto e i riferimenti temporali "
                        "per la revisione da parte del **team di ricerca**. Proseguiamo con il prossimo passaggio."
                        + exp_block
                    ),
                }

        # 2c. Modello certo (>= 0.55) su un'altra categoria -> flag per revisione
        else:
            return {
                "status": "FLAGGED_FOR_PSYCHOLOGIST",
                "is_success": False,
                "psychologist_flag": True,
                "flag_reason": (
                    f"Tempo {t_flag} ({ext_date or ext_phrase}) con predizione certa "
                    f"{pred_label} ({conf:.2f}) — richiesta revisione team ricerca"
                ),
                "feedback": (
                    "📝 **Grazie per il racconto.** Abbiamo registrato la tua risposta e il riferimento temporale "
                    "affinché il **team di ricerca possa valutarli in fase di analisi**. "
                    "Proseguiamo con il prossimo passaggio."
                    + exp_block
                ),
            }

    # 3. Gestione Confidenza sotto soglia (< 0.55)
    if not above_thresh:
        if not is_clarification_step:
            if trial.target_type == "SPECIFICA":
                clarify_prompt = (
                    f"🤔 **Vorrei un piccolo chiarimento** (confidenza modello: {conf:.0%} < 55%).\n\n"
                    "Dal tuo racconto non è ancora del tutto chiaro se si tratti di un **singolo episodio preciso** "
                    "oppure di un periodo o un'abitudine più ampia. Puoi aggiungere o chiarire **quando è successo "
                    "(un giorno specifico), dove ti trovavi e cosa è accaduto esattamente**?"
                    + exp_block
                )
            else:
                clarify_prompt = (
                    f"🤔 **Vorrei un piccolo chiarimento** (confidenza modello: {conf:.0%} < 55%).\n\n"
                    "Puoi chiarire meglio se stai descrivendo **una categoria generale di esperienze ricorrenti** "
                    "(es. *'Ogni volta che...'*, *'In generale...'*) anziché un singolo episodio?"
                    + exp_block
                )
            return {
                "status": "NEED_CLARIFICATION",
                "is_success": False,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": clarify_prompt,
            }
        else:
            return {
                "status": "FLAGGED_FOR_PSYCHOLOGIST",
                "is_success": False,
                "psychologist_flag": True,
                "flag_reason": (
                    f"Confidenza persistente sotto soglia dopo chiarimento "
                    f"({conf:.2f} < 0.55; classe top: {pred_label})"
                ),
                "feedback": (
                    "📝 **Grazie per il chiarimento.** Il tuo racconto presenta alcune sfumature particolari "
                    "che abbiamo registrato per la valutazione in fase di analisi da parte del **team di ricerca**. "
                    "Proseguiamo pure con il prossimo passaggio."
                    + exp_block
                ),
            }

    # 4. Valutazione Clinica ad Alta Confidenza (>= 0.55)
    if trial.target_type == "SPECIFICA":
        if pred_label == "SPECIFICA":
            if protocol == "c-MeST" or (protocol == "MemFlex" and session_num in [3, 4]):
                return {
                    "status": "NEED_ELABORATION",
                    "is_success": True,
                    "psychologist_flag": False,
                    "flag_reason": "",
                    "feedback": (
                        f"✅ **Ottimo! Hai recuperato un ricordo specifico** (confidenza: {conf:.0%}).\n\n"
                        "Prima di proseguire, prova ad **aggiungere qualche ulteriore dettaglio episodico** "
                        "direttamente qui sotto (es. **chi era con te, il luogo preciso, il momento o cosa hai provato**). "
                        "*(Se non hai altri dettagli da aggiungere, lascia il testo così com'è e premi Invia Risposta).*"
                        + exp_block
                    ),
                }
            return {
                "status": "COMPLETED_CUE",
                "is_success": True,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": f"✅ **Perfetto!** Ricordo specifico individuato correttamente ({conf:.0%})." + exp_block,
            }

        if attempt_num < 2:
            return {
                "status": "RETRY",
                "is_success": False,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": (
                    f"🔄 **Riproviamo (Tentativo 2/2):** La risposta attuale non risulta ancora un singolo episodio specifico.\n\n"
                    "Prova a raccontare al **passato** un **singolo evento preciso** durato meno di un giorno, "
                    "indicando **quando è successo, dove ti trovavi e con chi eri**."
                    + exp_block
                ),
            }
        else:
            return {
                "status": "FAILED_MOVE_NEXT",
                "is_success": False,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": (
                    "ℹ️ Hai completato i due tentativi per questa parola. Passiamo allo stimolo successivo."
                    + exp_block
                ),
            }

    else:
        if pred_label in ["CATEGORICA", "ESTESA"]:
            return {
                "status": "COMPLETED_CUE",
                "is_success": True,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": (
                    f"✅ **Ottimo lavoro di flessibilità!** Hai recuperato correttamente un ricordo "
                    f"**generale/tematico** ({pred_label.lower()}, {conf:.0%})."
                    + exp_block
                ),
            }

        if attempt_num < 2:
            return {
                "status": "RETRY",
                "is_success": False,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": (
                    "🔄 **Riproviamo (Tentativo 2/2):** La consegna richiedeva di **ampliare lo sguardo** "
                    "descrivendo **un'abitudine o una serie di episodi simili** (es. *'Ogni volta che...', 'Di solito...'*) "
                    "anziché un singolo giorno."
                    + exp_block
                ),
            }
        else:
            return {
                "status": "FAILED_MOVE_NEXT",
                "is_success": False,
                "psychologist_flag": False,
                "flag_reason": "",
                "feedback": "ℹ️ Passiamo ora allo stimolo successivo." + exp_block,
            }

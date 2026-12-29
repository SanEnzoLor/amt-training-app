import glob
import os
from datetime import datetime
import streamlit as st

# ==========================================
# 1. BDI-II (21 item, punteggio 0-63; item 16 e 18 a 7 opzioni)
# ==========================================
BDI2_INTRO = (
    "Il presente questionario consiste di 21 gruppi di affermazioni. Per ogni gruppo seleziona quella che meglio "
    "descrive come ti sei sentito nelle ultime due settimane (incluso oggi). Se più di una affermazione dello stesso "
    "gruppo descrive ugualmente bene come ti senti, seleziona il numero più elevato per quel gruppo. "
    "Non soffermarti troppo su ogni affermazione: la prima risposta è spesso la più accurata."
)

BDI2_ITEMS = [
    ("BDI_01", "1. Tristezza", [
        ("0", 0, "Non mi sento triste."),
        ("1", 1, "Mi sento triste per la maggior parte del tempo."),
        ("2", 2, "Mi sento sempre triste."),
        ("3", 3, "Mi sento così triste o infelice da non poterlo sopportare."),
    ]),
    ("BDI_02", "2. Pessimismo", [
        ("0", 0, "Non sono scoraggiato riguardo al mio futuro."),
        ("1", 1, "Mi sento più scoraggiato riguardo al mio futuro rispetto al solito."),
        ("2", 2, "Non mi aspetto nulla di buono per me."),
        ("3", 3, "Sento che il mio futuro è senza speranza e che continuerà a peggiorare."),
    ]),
    ("BDI_03", "3. Fallimento", [
        ("0", 0, "Non mi sento un fallito."),
        ("1", 1, "Ho fallito più di quanto avrei dovuto."),
        ("2", 2, "Se ripenso alla mia vita riesco a vedere solo una serie di fallimenti."),
        ("3", 3, "Ho la sensazione di essere un fallimento totale come persona."),
    ]),
    ("BDI_04", "4. Perdita di piacere", [
        ("0", 0, "Traggo lo stesso piacere di sempre dalle cose che faccio."),
        ("1", 1, "Non traggo più piacere dalle cose come un tempo."),
        ("2", 2, "Traggo molto poco piacere dalle cose che di solito mi divertivano."),
        ("3", 3, "Non riesco a trarre alcun piacere dalle cose che una volta mi piacevano."),
    ]),
    ("BDI_05", "5. Senso di colpa", [
        ("0", 0, "Non mi sento particolarmente in colpa."),
        ("1", 1, "Mi sento in colpa per molte cose che ho fatto o che avrei dovuto fare."),
        ("2", 2, "Mi sento molto spesso in colpa."),
        ("3", 3, "Mi sento sempre in colpa."),
    ]),
    ("BDI_06", "6. Sentimenti di punizione", [
        ("0", 0, "Non mi sento come se stessi subendo una punizione."),
        ("1", 1, "Sento che potrei essere punito."),
        ("2", 2, "Mi aspetto di essere punito."),
        ("3", 3, "Mi sento come se stessi subendo una punizione."),
    ]),
    ("BDI_07", "7. Autostima", [
        ("0", 0, "Considero me stesso come ho sempre fatto."),
        ("1", 1, "Credo meno in me stesso."),
        ("2", 2, "Sono deluso di me stesso."),
        ("3", 3, "Mi detesto."),
    ]),
    ("BDI_08", "8. Autocritica", [
        ("0", 0, "Non mi critico né mi biasimo più del solito."),
        ("1", 1, "Mi critico più spesso del solito."),
        ("2", 2, "Mi critico per tutte le mie colpe."),
        ("3", 3, "Mi biasimo per ogni cosa brutta che mi accade."),
    ]),
    ("BDI_09", "9. Suicidio", [
        ("0", 0, "Non ho alcun pensiero suicida."),
        ("1", 1, "Ho pensieri suicidi ma non li realizzerei."),
        ("2", 2, "Sento che starei meglio se morissi."),
        ("3", 3, "Se mi si presentasse l’occasione, non esiterei ad uccidermi."),
    ]),
    ("BDI_10", "10. Pianto", [
        ("0", 0, "Non piango più del solito."),
        ("1", 1, "Piango più del solito."),
        ("2", 2, "Piango per ogni minima cosa."),
        ("3", 3, "Ho spesso voglia di piangere ma non ci riesco."),
    ]),
    ("BDI_11", "11. Agitazione", [
        ("0", 0, "Non mi sento più agitato o teso del solito."),
        ("1", 1, "Mi sento più agitato o teso del solito."),
        ("2", 2, "Sono così nervoso o agitato al punto che mi è difficile rimanere fermo."),
        ("3", 3, "Sono così nervoso o agitato che devo continuare a muovermi o fare qualcosa."),
    ]),
    ("BDI_12", "12. Perdita di interessi", [
        ("0", 0, "Non ho perso interesse verso le altre persone o verso le attività."),
        ("1", 1, "Sono meno interessato agli altri o alle cose rispetto a prima."),
        ("2", 2, "Ho perso la maggior parte dell’interesse verso le altre persone o cose."),
        ("3", 3, "Mi risulta difficile interessarmi a qualsiasi cosa."),
    ]),
    ("BDI_13", "13. Indecisione", [
        ("0", 0, "Prendo decisioni come sempre."),
        ("1", 1, "Trovo più difficoltà del solito nel prendere decisioni."),
        ("2", 2, "Ho molte più difficoltà nel prendere decisioni rispetto al solito."),
        ("3", 3, "Non riesco a prendere nessuna decisione."),
    ]),
    ("BDI_14", "14. Senso di inutilità", [
        ("0", 0, "Non mi sento inutile."),
        ("1", 1, "Non mi sento valido e utile come un tempo."),
        ("2", 2, "Mi sento più inutile delle altre persone."),
        ("3", 3, "Mi sento completamente inutile su qualsiasi cosa."),
    ]),
    ("BDI_15", "15. Perdita di energia", [
        ("0", 0, "Ho la stessa energia di sempre."),
        ("1", 1, "Ho meno energia del solito."),
        ("2", 2, "Non ho energia sufficiente per fare la maggior parte delle cose."),
        ("3", 3, "Ho così poca energia che non riesco a fare nulla."),
    ]),
    ("BDI_16", "16. Sonno", [
        ("0", 0, "Non ho notato alcun cambiamento nel mio modo di dormire."),
        ("1a", 1, "Dormo un po’ più del solito."),
        ("1b", 1, "Dormo un po’ meno del solito."),
        ("2a", 2, "Dormo molto più del solito."),
        ("2b", 2, "Dormo molto meno del solito."),
        ("3a", 3, "Dormo quasi tutto il giorno."),
        ("3b", 3, "Mi sveglio 1-2 ore prima e non riesco a riaddormentarmi."),
    ]),
    ("BDI_17", "17. Irritabilità", [
        ("0", 0, "Non sono più irritabile del solito."),
        ("1", 1, "Sono più irritabile del solito."),
        ("2", 2, "Sono molto più irritabile del solito."),
        ("3", 3, "Sono sempre irritabile."),
    ]),
    ("BDI_18", "18. Appetito", [
        ("0", 0, "Non ho notato alcun cambiamento nel mio appetito."),
        ("1a", 1, "Il mio appetito è un po’ diminuito rispetto al solito."),
        ("1b", 1, "Il mio appetito è un po’ aumentato rispetto al solito."),
        ("2a", 2, "Il mio appetito è molto diminuito rispetto al solito."),
        ("2b", 2, "Il mio appetito è molto aumentato rispetto al solito."),
        ("3a", 3, "Non ho per niente appetito."),
        ("3b", 3, "Mangerei in qualsiasi momento."),
    ]),
    ("BDI_19", "19. Concentrazione", [
        ("0", 0, "Riesco a concentrarmi come sempre."),
        ("1", 1, "Non riesco a concentrarmi come al solito."),
        ("2", 2, "Trovo difficile concentrarmi per molto tempo."),
        ("3", 3, "Non riesco a concentrarmi su nulla."),
    ]),
    ("BDI_20", "20. Fatica", [
        ("0", 0, "Non sono più stanco o affaticato del solito."),
        ("1", 1, "Mi stanco e mi affatico più facilmente del solito."),
        ("2", 2, "Sono così stanco e affaticato che non riesco a fare molte delle cose che facevo prima."),
        ("3", 3, "Sono talmente stanco e affaticato che non riesco più a fare nessuna delle cose che facevo prima."),
    ]),
    ("BDI_21", "21. Sesso", [
        ("0", 0, "Non ho notato alcun cambiamento recente nel mio interesse verso il sesso."),
        ("1", 1, "Sono meno interessato al sesso rispetto a prima."),
        ("2", 2, "Ora sono molto meno interessato al sesso."),
        ("3", 3, "Ho completamente perso l’interesse verso il sesso."),
    ]),
]

# ==========================================
# 2. RRS (22 item, scala 1-4: Mai / A volte / Spesso / Sempre)
# ==========================================
RRS_INTRO = (
    "Gli individui pensano e agiscono in molti modi diversi quando si sentono depressi. "
    "Leggi ciascuno dei seguenti item e indica se, quando ti senti giù, triste o depresso, lo pensi o lo fai "
    "'mai', 'a volte', 'spesso' o 'sempre'. Indica cortesemente cosa fai di solito, non cosa pensi di dover fare, "
    "selezionando il numero per indicare quanto ogni problema ti affligge:"
)
RRS_OPTIONS = {1: "1 - Mai", 2: "2 - A volte", 3: "3 - Spesso", 4: "4 - Sempre"}
RRS_ITEMS = [
    ("RRS_01", "1. Pensare a quanto ti senti solo"),
    ("RRS_02", "2. Pensare “Non sarò in grado di svolgere il mio lavoro se non mi libero di questo”"),
    ("RRS_03", "3. Pensare alle tue sensazioni di stanchezza e malessere"),
    ("RRS_04", "4. Pensare a quanto sia difficile concentrarti"),
    ("RRS_05", "5. Pensare “Cosa ho fatto per meritarmi questo?”"),
    ("RRS_06", "6. Pensare a quanto ti senti passivo e demotivato"),
    ("RRS_07", "7. Analizzare eventi recenti per cercare di capire perché sei depresso"),
    ("RRS_08", "8. Pensare al fatto che ti sembra di non sentire più niente"),
    ("RRS_09", "9. Pensare “Perché non riesco a mettermi in moto?”"),
    ("RRS_10", "10. Pensare “Perché reagisco sempre in questo modo?”"),
    ("RRS_11", "11. Andare via da solo e pensare al perché ti senti in questo modo"),
    ("RRS_12", "12. Scrivere cosa stai pensando e analizzarlo"),
    ("RRS_13", "13. Pensare a una situazione recente, desiderando che fosse andata meglio"),
    ("RRS_14", "14. Pensare “Non riuscirò a concentrarmi se continuo a sentirmi in questo modo”"),
    ("RRS_15", "15. Pensare “Perché ho problemi che gli altri non hanno?”"),
    ("RRS_16", "16. Pensare “Perché non tratto meglio le cose?”"),
    ("RRS_17", "17. Pensare a quanto ti senti triste"),
    ("RRS_18", "18. Pensare a tutte le tue mancanze, difetti, colpe, errori"),
    ("RRS_19", "19. Pensare al fatto che non te la senti di far nulla"),
    ("RRS_20", "20. Analizzare la tua personalità per cercare di capire perché sei depresso"),
    ("RRS_21", "21. Andare da solo in un qualche posto per pensare alle tue emozioni"),
    ("RRS_22", "22. Pensare a quanto ti senti arrabbiato con te stesso"),
]
RRS_BROODING_IDX = {"RRS_05", "RRS_10", "RRS_13", "RRS_15", "RRS_16"}
RRS_REFLECTION_IDX = {"RRS_07", "RRS_11", "RRS_12", "RRS_20", "RRS_21"}

# ==========================================
# 3. PCL-5 (Criterio A + 20 item condizionali sull'ultima settimana)
# ==========================================
PCL5_CRITERION_A_PROMPT = (
    "**Hai mai vissuto uno dei seguenti eventi: rischio di morte, minaccia concreta di lesioni gravi o atti di violenza? "
    "In una o più delle seguenti modalità?**\n"
    "- Sperimentando in prima persona l'evento o gli eventi.\n"
    "- Assistendo a un evento o gli eventi verificati ad altri.\n"
    "- Apprendendo che l'evento è accaduto a un parente o a un amico stretto.\n"
    "- Sperimentando un'esposizione ripetuta a dettagli estremi di eventi non noti verificati ad altri "
    "(e.g., i primi soccorcorritori che raccolgono parti di corpi; gli agenti di polizia ripetutamente esposti a dettagli di abusi su minori)."
)
PCL5_INTRO = (
    "Qui sotto viene riportata una lista di problemi che talvolta le persone presentano in risposta a esperienze "
    "molto stressanti. Leggi ogni problema attentamente e seleziona il numero per indicare quanto ogni problema "
    "ti ha afflitto nell'ultima settimana:"
)
PCL5_OPTIONS = {0: "0 - Per niente", 1: "1 - Poco", 2: "2 - Moderatamente", 3: "3 - Molto", 4: "4 - Moltissimo"}
PCL5_ITEMS = [
    ("PCL_01", "1. Ricordi ripetuti, disturbanti e indesiderati dell'esperienza stressante che hai subito?"),
    ("PCL_02", "2. Sogni ricorrenti e disturbanti dell'esperienza stressante?"),
    ("PCL_03", "3. Avere la sensazione o comportarsi improvvisamente come se l'esperienza stressante si stesse verificando nuovamente (come se si rivivesse la stessa esperienza)?"),
    ("PCL_04", "4. Sentirti molto turbato/a quando qualcosa ti ricorda l'esperienza stressante?"),
    ("PCL_05", "5. Avere forti reazioni fisiche quando qualcosa ti ricorda l'esperienza stressante (per esempio battito del cuore accelerato, respiro affannoso, sudorazione)?"),
    ("PCL_06", "6. Evitare ricordi, pensieri o sensazioni legati all'esperienza stressante?"),
    ("PCL_07", "7. Evitare qualunque cosa ti ricordi l'esperienza stressante (per esempio, persone, luoghi, conversazioni, attività, oggetti o situazioni)?"),
    ("PCL_08", "8. Problemi a ricordare elementi importanti dell'esperienza stressante?"),
    ("PCL_09", "9. Avere opinioni fortemente negative di sé, di altre persone o del mondo (per esempio, avere pensieri del tipo: Io sono una cattiva persona, c'è realmente qualcosa che non va in me, non ci si può fidare di nessuno, il mondo intero è pericoloso)?"),
    ("PCL_10", "10. Incolpare se stesso/a o altre persone dell'esperienza stressante o di ciò che è accaduto in seguito?"),
    ("PCL_11", "11. Avere sentimenti fortemente negativi come paura, terrore, rabbia, senso di colpa o vergogna?"),
    ("PCL_12", "12. Perdita di interesse alle attività che solitamente ti piacevano?"),
    ("PCL_13", "13. Sentirti distante o isolato/a dal prossimo?"),
    ("PCL_14", "14. Avere difficoltà a provare sentimenti positivi (per esempio, sentirti incapace di provare felicità o sentimenti di affetto nei confronti di persone a te care)?"),
    ("PCL_15", "15. Avere un comportamento irritabile, accessi di rabbia, o reazioni aggressive?"),
    ("PCL_16", "16. Correre troppi rischi o fare cose che potrebbero causarti danno?"),
    ("PCL_17", "17. Essere ipervigile, guardingo/a o sempre all'erta?"),
    ("PCL_18", "18. Sentirti in tensione o spaventarti facilmente?"),
    ("PCL_19", "19. Avere difficoltà di concentrazione?"),
    ("PCL_20", "20. Avere difficoltà ad addormentarti o a dormire?"),
]


# ==========================================
# 4. RENDERING STREAMLIT
# ==========================================
def render_demographics_form() -> dict | None:
    st.subheader("📄 Nota Informativa sullo Studio")

    pdf_path = "nota_informativa.pdf"
    if not os.path.exists(pdf_path):
        pdf_candidates = sorted(glob.glob("*.pdf"))
        if pdf_candidates:
            pdf_path = pdf_candidates[0]

    if os.path.exists(pdf_path):
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
        if hasattr(st, "pdf"):
            try:
                st.pdf(pdf_bytes, height=480)
            except Exception:
                st.info("Puoi consultare o salvare la Nota Informativa tramite il pulsante qui sotto.")
        st.download_button(
            "📥 Scarica la Nota Informativa (PDF)",
            data=pdf_bytes,
            file_name="Nota_Informativa_Studio.pdf",
            mime="application/pdf",
        )
    else:
        st.warning("Carica il file `nota_informativa.pdf` nella cartella principale del repository per visualizzarlo qui.")

    st.divider()
    st.subheader("📋 1. Consenso e Informazioni Socio-Demografiche")

    with st.form("demographics_form"):
        consent = st.checkbox(
            "Dichiaro di aver letto la Nota Informativa sullo studio sopra riportata e acconsento "
            "al trattamento dei dati in forma pseudonimizzata a fini di ricerca scientifica."
        )
        c1, c2, c3 = st.columns(3)
        with c1:
            eta = st.number_input("Età (anni)", min_value=18, max_value=80, value=30, step=1)
            gender = st.selectbox("Genere", ["Femminile", "Maschile", "Non binario / Altro", "Preferisco non rispondere"])
        with c2:
            lingua = st.selectbox("Lingua madre / prevalente", ["Italiano (Madrelingua)", "Italiano (Bilingue)", "Altra lingua (fluente in Italiano)"])
            educazione = st.selectbox(
                "Livello di Istruzione",
                [
                    "Scuola primaria",
                    "Scuola secondaria di primo grado",
                    "Scuola secondaria di secondo grado",
                    "Istituto tecnico superiore",
                    "Università triennale",
                    "Università magistrale",
                    "Dottorato",
                ],
            )
        with c3:
            occupazione = st.selectbox("Occupazione", ["SI", "NO"])
            caregiver = st.selectbox("Svolgi ruolo di Caregiver familiare?", ["No", "Sì, part-time / occasionale", "Sì, convivente / principale"])

        limitazione = st.selectbox(
            "Presenti limitazioni fisiche, sensoriali o cliniche rilevanti per l'uso del PC/microfono?",
            ["Nessuna limitazione", "Difficoltà visive/uditive lievi", "Difficoltà motorie nella digitazione (preferisco uso vocale)", "Difficoltà nel parlato (preferisco uso testuale)", "Altro"],
        )

        if st.form_submit_button("Prosegui ai Questionari ➡️", type="primary"):
            if not consent:
                st.error("È necessario confermare il consenso informato per procedere.")
                return None
            return {
                "Eta": int(eta),
                "Gender": gender,
                "Lingua": lingua,
                "Educazione": educazione,
                "Occupazione": occupazione,
                "Caregiver": caregiver,
                "Limitazione": limitazione,
            }
    return None


def render_clinical_questionnaires(phase_label: str = "T0_PRE") -> dict | None:
    st.subheader(f"📝 Questionari di Autovalutazione ({'Iniziali' if phase_label == 'T0_PRE' else 'Conclusivi Post-Training'})")

    # --- 1. BDI-II ---
    st.markdown("### 1. Beck Depression Inventory - II (BDI-II)")
    st.caption(BDI2_INTRO)
    bdi_scores = {}
    bdi_raw_codes = {}
    for code, title, options in BDI2_ITEMS:
        idx = st.radio(
            title,
            options=list(range(len(options))),
            format_func=lambda i, opts=options: f"{opts[i][0]} — {opts[i][2]}",
            index=0,
            key=f"{phase_label}_{code}",
        )
        bdi_raw_codes[code] = options[idx][0]
        bdi_scores[code] = int(options[idx][1])

    st.divider()

    # --- 2. RRS ---
    st.markdown("### 2. Ruminative Response Scale (RRS)")
    st.caption(RRS_INTRO)
    rrs_answers = {}
    for code, prompt in RRS_ITEMS:
        choice = st.radio(
            prompt,
            options=list(RRS_OPTIONS.keys()),
            format_func=lambda x: RRS_OPTIONS[x],
            horizontal=True,
            key=f"{phase_label}_{code}",
        )
        rrs_answers[code] = int(choice)

    st.divider()

    # --- 3. PCL-5 (Criterio A -> Parte B visibile solo se SI) ---
    st.markdown("### 3. Posttraumatic Stress Disorder Checklist - 5 (PCL-5)")
    st.markdown(PCL5_CRITERION_A_PROMPT)
    pcl_criterion_a = st.radio(
        "Risposta Criterio A:",
        options=["NO", "SI"],
        index=0,
        horizontal=True,
        key=f"{phase_label}_PCL_CRIT_A",
    )

    pcl_answers = {}
    if pcl_criterion_a == "SI":
        st.caption(PCL5_INTRO)
        for code, prompt in PCL5_ITEMS:
            choice = st.radio(
                prompt,
                options=list(PCL5_OPTIONS.keys()),
                format_func=lambda x: PCL5_OPTIONS[x],
                horizontal=True,
                key=f"{phase_label}_{code}",
            )
            pcl_answers[code] = int(choice)

    st.divider()
    if st.button("✅ Conferma e Salva Questionari", type="primary", key=f"{phase_label}_submit_btn"):
        bdi_total = sum(bdi_scores.values())
        rrs_total = sum(rrs_answers.values())
        rrs_brooding = sum(v for k, v in rrs_answers.items() if k in RRS_BROODING_IDX)
        rrs_reflection = sum(v for k, v in rrs_answers.items() if k in RRS_REFLECTION_IDX)

        if pcl_criterion_a == "SI" and pcl_answers:
            pcl_vals = list(pcl_answers.values())
            pcl_data = {
                "criterion_A": "SI",
                "total": sum(pcl_vals),
                "cluster_B": sum(pcl_vals[0:5]),
                "cluster_C": sum(pcl_vals[5:7]),
                "cluster_D": sum(pcl_vals[7:14]),
                "cluster_E": sum(pcl_vals[14:20]),
                "items": pcl_answers,
            }
        else:
            pcl_data = {
                "criterion_A": "NO",
                "total": 0,
                "cluster_B": 0,
                "cluster_C": 0,
                "cluster_D": 0,
                "cluster_E": 0,
                "items": {},
            }

        return {
            "completed_at": datetime.now().isoformat(timespec="seconds"),
            "phase": phase_label,
            "BDI2": {
                "total": bdi_total,
                "items": bdi_scores,
                "raw_codes": bdi_raw_codes,
            },
            "RRS": {
                "total": rrs_total,
                "brooding": rrs_brooding,
                "reflection": rrs_reflection,
                "items": rrs_answers,
            },
            "PCL5": pcl_data,
        }
    return None

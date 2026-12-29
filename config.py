# ==========================================
# CONFIGURAZIONE STUDIO CLINICO
# ==========================================

# Imposta ["A", "B"] per 2 gruppi (c-MeST vs MemFlex)
# oppure ["A", "B", "C"] per includere il Gruppo C di controllo (Lista d'Attesa)
STUDY_ARMS = ["A", "B", "C"]

# Intervallo indicativo (in giorni) tra una sessione e la successiva (es. 1=giornaliero, 2=a giorni alterni, 7=settimanale)
SESSION_INTERVAL_DAYS = 2

# Giorni di attesa indicativi prima del Post-Test (T1) per l'eventuale Gruppo C di controllo
CONTROL_WAIT_DAYS = 16

# Numero di checkpoint dei 5 fold da scaricare dal repo privato Hugging Face
FOLD_CHECKPOINT_FILES = [
    "fold_1/best-checkpoint-loss.ckpt",
    "fold_2/best-checkpoint-loss.ckpt",
    "fold_3/best-checkpoint-loss.ckpt",
    "fold_4/best-checkpoint-loss.ckpt",
    "fold_5/best-checkpoint-loss.ckpt",
]

CONFIDENCE_THRESHOLD = 0.55
COSINE_SIM_THRESHOLD = 0.80
SAVE_RAW_AUDIO_TO_GITHUB = False

ARM_CONFIG = {
    "A": {
        "protocol": "c-MeST",
        "name": "Programma A — Allenamento alla Specificità della Memoria (c-MeST)",
        "total_sessions": 7,
        "estimated_duration_min": "15–20 minuti per sessione",
        "cadence_label": f"Ogni {SESSION_INTERVAL_DAYS} giorni circa (non vincolante)",
        "purpose": (
            "Questo training cognitivo ha lo scopo di allenare la capacità di recuperare "
            "**ricordi autobiografici specifici** (episodi singoli, ben collocati nel tempo e nello spazio, "
            "durati meno di 24 ore) a partire da parole guida emotive e neutre, arricchendoli di dettagli contestuali."
        ),
    },
    "B": {
        "protocol": "MemFlex",
        "name": "Programma B — Allenamento alla Flessibilità della Memoria (MemFlex)",
        "total_sessions": 8,
        "estimated_duration_min": "15–20 minuti per sessione",
        "cadence_label": f"Ogni {SESSION_INTERVAL_DAYS} giorni circa (non vincolante)",
        "purpose": (
            "Questo training cognitivo ha lo scopo di potenziare il **bilanciamento**, l'**elaborazione dei dettagli** "
            "e la **flessibilità della memoria autobiografica**, allenando la capacità di passare agilmente "
            "tra ricordi specifici (utili nella risoluzione di problemi) e ricordi generali/categoriali "
            "(utili per sintetizzare esperienze passate)."
        ),
    },
    "C": {
        "protocol": "Controllo",
        "name": "Programma C — Monitoraggio Longitudinale (Gruppo di Controllo)",
        "total_sessions": 0,
        "estimated_duration_min": "10–15 minuti (solo valutazione finale)",
        "cadence_label": f"Secondo accesso previsto tra circa {CONTROL_WAIT_DAYS} giorni",
        "purpose": (
            "Sei stato assegnato al gruppo di monitoraggio longitudinale. In questa fase non dovrai svolgere "
            "sessioni intermedie al computer: ti chiediamo di conservare il tuo codice personale e riaccedere "
            f"tra circa **{CONTROL_WAIT_DAYS} giorni** per compilare i questionari conclusivi."
        ),
    },
}

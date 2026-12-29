import pandas as pd


class CanonicalStimuliProvider:
    """
    Estrae in modo 100% deterministico da ANEW_ita.csv le parole stimolo
    nel range canonico, garantendo:
    - stessa identica sequenza di parole per tutti i soggetti dello stesso gruppo/sessione;
    - nessuna parola ripetuta tra una sessione e le successive.
    """
    def __init__(self, csv_path: str = "ANEW_ita.csv"):
        df = pd.read_csv(csv_path)
        if len(df.columns) == 1:
            df = pd.read_csv(csv_path, sep=";")
        df.columns = [c.strip() for c in df.columns]

        for col in ["Num_AN", "M_Val", "SD_Val", "M_Aro", "M_Dom", "M_Fam", "M_Ima", "M_Con", "Ln_Colfis"]:
            if col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
                df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["Ita_Word", "M_Val", "M_Aro", "M_Dom"]).reset_index(drop=True)

        # Range canonico ad alta familiarità, frequenza e immaginabilità, ordinato per minor varianza normativa (SD_Val)
        common = (df["M_Fam"] >= 5.5) & (df["Ln_Colfis"] >= 2.5) & (df["M_Ima"] >= 4.8)
        self.pos_pool = df[common & df["M_Val"].between(7.0, 8.8) & df["M_Aro"].between(3.5, 7.5)].sort_values(by=["SD_Val", "Num_AN"]).reset_index(drop=True)
        self.neu_pool = df[common & df["M_Val"].between(4.5, 5.5) & df["M_Aro"].between(3.0, 6.5)].sort_values(by=["SD_Val", "Num_AN"]).reset_index(drop=True)
        self.neg_pool = df[common & df["M_Val"].between(1.8, 3.5) & df["M_Aro"].between(4.0, 7.5)].sort_values(by=["SD_Val", "Num_AN"]).reset_index(drop=True)

    def _slice_records(self, pool: pd.DataFrame, start: int, count: int, valence_tag: str) -> list[dict]:
        sub = pool.iloc[start : start + count]
        return [
            {
                "Num_AN": int(r["Num_AN"]) if pd.notna(r.get("Num_AN")) else None,
                "word": str(r["Ita_Word"]).strip(),
                "valence_tag": valence_tag,
                "M_Val": round(float(r["M_Val"]), 2),
                "M_Aro": round(float(r["M_Aro"]), 2),
                "M_Dom": round(float(r["M_Dom"]), 2),
                "M_Con": round(float(r["M_Con"]), 2) if pd.notna(r.get("M_Con")) else None,
                "M_Ima": round(float(r["M_Ima"]), 2) if pd.notna(r.get("M_Ima")) else None,
            }
            for _, r in sub.iterrows()
        ]

    def get_session_stimuli(self, protocol: str, session_num: int) -> list[dict]:
        """
        Restituisce la lista ordinata e intercalata di parole stimolo per la sessione corrente:
        - c-MeST:
          * Sessioni 1–3 (1 ricordo/parola): 3 Positive + 3 Neutre + 3 Negative = 9 parole (9 ricordi)
          * Sessioni 4–7 (2 ricordi/parola): 2 Positive + 2 Neutre + 2 Negative = 6 parole (12 ricordi)
        - MemFlex:
          * Sessioni 1–4 (Bilanciamento & Elaborazione): 4 Positive + 4 Neutre = 8 parole
          * Sessioni 5–8 (Flessibilità Specifica/Categorica): 3 Positive + 3 Neutre + 3 Negative = 9 parole
        """
        if protocol == "c-MeST":
            pos_offset = sum(3 if s <= 3 else 2 for s in range(1, session_num))
            count = 3 if session_num <= 3 else 2
            pos = self._slice_records(self.pos_pool, pos_offset, count, "Positiva")
            neu = self._slice_records(self.neu_pool, pos_offset, count, "Neutra")
            neg = self._slice_records(self.neg_pool, pos_offset, count, "Negativa")
            interleaved = []
            for i in range(count):
                interleaved.extend([pos[i], neu[i], neg[i]])
            return interleaved

        elif protocol == "MemFlex":
            if session_num <= 4:
                offset = (session_num - 1) * 4
                pos = self._slice_records(self.pos_pool, offset, 4, "Positiva")
                neu = self._slice_records(self.neu_pool, offset, 4, "Neutra")
                interleaved = []
                for i in range(4):
                    interleaved.extend([pos[i], neu[i]])
                return interleaved
            else:
                base_offset = 16 + (session_num - 5) * 3
                neg_offset = (session_num - 5) * 3
                pos = self._slice_records(self.pos_pool, base_offset, 3, "Positiva")
                neu = self._slice_records(self.neu_pool, base_offset, 3, "Neutra")
                neg = self._slice_records(self.neg_pool, neg_offset, 3, "Negativa")
                interleaved = []
                for i in range(3):
                    interleaved.extend([pos[i], neu[i], neg[i]])
                return interleaved

        return []

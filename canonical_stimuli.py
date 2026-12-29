import pandas as pd


class CanonicalStimuliProvider:
    """
    Estrae da ANEW_ita.csv le parole stimolo usando i range derivati da ANEW_ita.ipynb
    per le parole base (Positive vs Negative) e, per le Neutre, gli stessi criteri con
    M_Val strettamente compreso tra M_Val_max delle negative (3.50) e M_Val_min delle positive (7.05).
    """

    POS_VAL_RANGE = (7.05, 8.55)
    NEG_VAL_RANGE = (2.00, 3.50)
    NEU_VAL_RANGE = (3.51, 7.04)  # > max(NEG) e < min(POS)

    ENV_RANGES = {
        "M_Fam": (5.40, 8.40),
        "M_Con": (3.40, 5.80),
        "M_Ima": (4.80, 7.40),
        "M_Aro": (3.40, 7.20),
        "M_Dom": (3.30, 7.30),
        "Ln_Colfis": (2.10, 6.10),
        "N_OrtNeig": (0.50, 7.00),
    }

    def __init__(self, csv_path: str = "ANEW_ita.csv"):
        df = pd.read_csv(csv_path)
        if len(df.columns) == 1:
            df = pd.read_csv(csv_path, sep=";")
        df.columns = [c.strip() for c in df.columns]

        num_cols = [
            "Num_AN", "M_Val", "SD_Val", "M_Aro", "SD_Aro",
            "M_Dom", "SD_Dom", "M_Fam", "SD_Fam", "M_Ima", "SD_Ima",
            "M_Con", "SD_Con", "Ln_Colfis", "N_OrtNeig",
        ]
        for col in num_cols:
            if col in df.columns:
                if df[col].dtype == object:
                    df[col] = df[col].astype(str).str.replace(",", ".", regex=False)
                df[col] = pd.to_numeric(df[col], errors="coerce")

        self.df = df.dropna(subset=["Ita_Word", "M_Val", "M_Aro", "M_Dom"]).reset_index(drop=True)
        self.pos_pool = self._build_pool("Positiva", self.POS_VAL_RANGE)
        self.neu_pool = self._build_pool("Neutra", self.NEU_VAL_RANGE)
        self.neg_pool = self._build_pool("Negativa", self.NEG_VAL_RANGE)

    def _build_pool(self, valence_tag: str, val_range: tuple[float, float]) -> pd.DataFrame:
        df = self.df
        lo_v, hi_v = val_range
        if valence_tag == "Neutra":
            val_mask = (df["M_Val"] > self.NEG_VAL_RANGE[1]) & (df["M_Val"] < self.POS_VAL_RANGE[0])
        else:
            val_mask = df["M_Val"].between(lo_v, hi_v, inclusive="both")

        tiers = [
            ["M_Fam", "M_Con", "M_Ima", "M_Aro", "M_Dom", "Ln_Colfis", "N_OrtNeig"],
            ["M_Fam", "M_Ima", "M_Aro", "M_Dom", "Ln_Colfis"],
            ["M_Fam", "M_Aro", "M_Dom"],
        ]
        for cols in tiers:
            mask = val_mask.copy()
            for col in cols:
                if col in df.columns and df[col].notna().any():
                    lo, hi = self.ENV_RANGES[col]
                    mask &= df[col].between(lo, hi, inclusive="both")
            sub = df[mask].copy()
            if len(sub) >= 24:
                if valence_tag == "Neutra":
                    # Privilegia parole vicine al centro della fascia neutra e a bassa varianza
                    sub["_neu_dist"] = (sub["M_Val"] - 5.275).abs()
                    sub = sub.sort_values(by=["_neu_dist", "SD_Val", "Num_AN"]).drop(columns=["_neu_dist"])
                else:
                    sub = sub.sort_values(by=["SD_Val", "Num_AN"])
                return sub.reset_index(drop=True)

        return df[val_mask].sort_values(by=["SD_Val", "Num_AN"]).reset_index(drop=True)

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
                "M_Fam": round(float(r["M_Fam"]), 2) if pd.notna(r.get("M_Fam")) else None,
                "Ln_Colfis": round(float(r["Ln_Colfis"]), 2) if pd.notna(r.get("Ln_Colfis")) else None,
                "N_OrtNeig": float(r["N_OrtNeig"]) if pd.notna(r.get("N_OrtNeig")) else None,
            }
            for _, r in sub.iterrows()
        ]

    def get_session_stimuli(self, protocol: str, session_num: int) -> list[dict]:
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

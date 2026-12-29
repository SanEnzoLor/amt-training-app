import gc
import os
from datetime import datetime, date, timedelta
import numpy as np
import pandas as pd
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import spacy
from spacy.matcher import Matcher
from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from config import FOLD_CHECKPOINT_FILES

LOCAL_CACHE_DIR = "/tmp/hf_cache"
os.makedirs(LOCAL_CACHE_DIR, exist_ok=True)
os.environ["HF_HOME"] = LOCAL_CACHE_DIR

AMT_LABEL_MAP = {
    'SPECIFICA': 0,
    'ESTESA': 1,
    'CATEGORICA': 2,
    'ASSOCIAZIONE SEMANTICA': 3,
    'OMISSIONE/ERRORE': 4,
}
ID_TO_LABEL = {v: k for k, v in AMT_LABEL_MAP.items()}


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        if alpha is not None:
            if not isinstance(alpha, torch.Tensor):
                alpha = torch.tensor(alpha, dtype=torch.float32)
            self.register_buffer('alpha', alpha)
        else:
            self.alpha = None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            focal = self.alpha[targets] * focal
        return focal.mean() if self.reduction == 'mean' else focal


class BERTAMTClassifier(pl.LightningModule):
    def __init__(
        self,
        model_name="dbmdz/bert-base-italian-uncased",
        num_classes=5,
        lr=2e-5,
        use_soft_labels=False,
        soft_loss_type="soft_focal",
        class_weights=None,
        freeze_encoder_layers=0,
        gamma=1.5,
        warmup=0.2,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['class_weights'])
        self.num_classes = num_classes
        self.use_soft_labels = use_soft_labels
        if class_weights is not None:
            self.register_buffer('class_weights', class_weights)
        else:
            self.register_buffer('class_weights', torch.ones(num_classes, dtype=torch.float32))
        self.focal_loss_fn = FocalLoss(alpha=self.class_weights, gamma=gamma)
        self.config = AutoConfig.from_pretrained(model_name, num_labels=num_classes, cache_dir=LOCAL_CACHE_DIR)
        self.bert = AutoModelForSequenceClassification.from_config(self.config)

    def forward(self, input_ids, attention_mask):
        return self.bert(input_ids=input_ids, attention_mask=attention_mask)


class AMTSoftEnsembleEvaluator:
    """
    Scarica i 5 checkpoint dal repository privato Hugging Face Hub e applica
    la quantizzazione dinamica int8 su CPU per restare entro ~600 MB di RAM su Streamlit Cloud.
    """
    def __init__(
        self,
        hf_repo_id: str,
        hf_token: str,
        model_name: str = "dbmdz/bert-base-italian-uncased",
        max_len: int = 512,
        confidence_threshold: float = 0.55,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_len = max_len
        self.confidence_threshold = confidence_threshold
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=LOCAL_CACHE_DIR)

        self.models = []
        for ckpt_rel_path in FOLD_CHECKPOINT_FILES:
            local_ckpt = hf_hub_download(
                repo_id=hf_repo_id,
                filename=ckpt_rel_path,
                token=hf_token,
                cache_dir=LOCAL_CACHE_DIR,
            )
            model = BERTAMTClassifier.load_from_checkpoint(local_ckpt, strict=True, map_location="cpu")
            model.eval()
            model.freeze()
            if self.device.type == "cpu":
                model.bert = torch.quantization.quantize_dynamic(
                    model.bert, {torch.nn.Linear}, dtype=torch.qint8
                )
            else:
                model.to(self.device)
            self.models.append(model)
            gc.collect()

    def _tokenize(self, text: str):
        enc = self.tokenizer(
            str(text).strip(),
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    @torch.no_grad()
    def predict(self, text: str) -> dict:
        input_ids, attention_mask = self._tokenize(text)
        fold_probs, fold_preds = [], []
        for model in self.models:
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
            fold_probs.append(probs)
            fold_preds.append(int(np.argmax(probs)))

        avg_probs = np.mean(fold_probs, axis=0)
        order = np.argsort(avg_probs)[::-1]
        pred_id, runner_id = int(order[0]), int(order[1])
        max_prob, runner_prob = float(avg_probs[pred_id]), float(avg_probs[runner_id])
        votes = sum(1 for p in fold_preds if p == pred_id)

        return {
            "predicted_id": pred_id,
            "predicted_label": ID_TO_LABEL[pred_id],
            "confidence": max_prob,
            "runner_up_label": ID_TO_LABEL[runner_id],
            "runner_up_prob": runner_prob,
            "fold_agreement": f"{votes}/{len(self.models)}",
            "is_above_threshold": max_prob >= self.confidence_threshold,
            "probs": {ID_TO_LABEL[i]: round(float(avg_probs[i]), 4) for i in range(len(avg_probs))},
        }

    @torch.no_grad()
    def compute_cosine_similarity(self, text_1: str, text_2: str) -> float:
        if not text_1 or not text_2:
            return 0.0
        embs = []
        for txt in (text_1, text_2):
            input_ids, attention_mask = self._tokenize(txt)
            mask_exp = attention_mask.unsqueeze(-1).float()
            sum_mask = torch.clamp(mask_exp.sum(dim=1), min=1e-9)
            fold_vecs = []
            for model in self.models:
                base_enc = getattr(model.bert, model.bert.base_model_prefix)
                hidden = base_enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
                pooled = torch.sum(hidden * mask_exp, dim=1) / sum_mask
                fold_vecs.append(F.normalize(pooled, p=2, dim=-1))
            embs.append(F.normalize(torch.mean(torch.stack(fold_vecs, dim=0), dim=0), p=2, dim=-1))
        return round(float(F.cosine_similarity(embs[0], embs[1], dim=-1).item()), 4)


class CloudWhisperTranscriber:
    """
    Trascrizione vocale Whisper tramite API (Groq o OpenAI):
    latenza < 0.5 secondi e 0 MB di RAM consumati su Streamlit Cloud.
    """
    def __init__(self, api_key: str, provider: str = "groq"):
        self.api_key = api_key
        if provider == "groq":
            self.url = "https://api.groq.com/openai/v1/audio/transcriptions"
            self.model = "whisper-large-v3"
        else:
            self.url = "https://api.openai.com/v1/audio/transcriptions"
            self.model = "whisper-1"

    def transcribe_bytes(self, audio_bytes: bytes, filename: str = "recording.wav") -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": (filename, audio_bytes, "audio/wav")}
        data = {"model": self.model, "language": "it", "response_format": "json"}
        resp = requests.post(self.url, headers=headers, files=files, data=data, timeout=30)
        resp.raise_for_status()
        return resp.json().get("text", "").strip()


class ClinicalNLPAnalyzer:
    """Analisi temporale, NER, morfologia tempi verbali ed emozioni ANEW_ita tramite spaCy."""
    NEGATION_WORDS = {"non", "mai", "senza", "nessuno", "nessuna", "affatto", "mica", "neanche", "nemmeno"}
    WORD_NUMS = {
        "uno": 1, "un": 1, "una": 1, "due": 2, "tre": 3, "quattro": 4,
        "cinque": 5, "sei": 6, "sette": 7, "otto": 8, "nove": 9, "dieci": 10,
    }
    MONTHS_IT = {
        "gennaio": 1, "febbraio": 2, "marzo": 3, "aprile": 4, "maggio": 5, "giugno": 6,
        "luglio": 7, "agosto": 8, "settembre": 9, "ottobre": 10, "novembre": 11, "dicembre": 12,
    }

    def __init__(self, anew_csv_path: str = "ANEW_ita.csv"):
        self.nlp = spacy.load("it_core_news_sm")
        self.matcher = Matcher(self.nlp.vocab)
        self._setup_patterns()
        self.anew_lexicon = self._build_anew_lexicon(anew_csv_path)

    def _setup_patterns(self):
        num_t = {"LIKE_NUM": True}
        wnum_t = {"LOWER": {"IN": list(self.WORD_NUMS.keys())}}
        self.matcher.add("TEMP_FUTURE", [
            [{"LOWER": {"IN": ["domani", "dopodomani"]}}],
            [{"LOWER": {"IN": ["tra", "fra"]}}, num_t, {"LEMMA": {"IN": ["giorno", "settimana", "mese", "anno"]}}],
            [{"LOWER": {"IN": ["tra", "fra"]}}, wnum_t, {"LEMMA": {"IN": ["giorno", "settimana", "mese", "anno"]}}],
            [{"LEMMA": {"IN": ["settimana", "mese", "anno"]}}, {"LEMMA": "prossimo"}],
            [{"LEMMA": "prossimo"}, {"LEMMA": {"IN": ["settimana", "mese", "anno"]}}],
        ])
        self.matcher.add("TEMP_TODAY", [[{"LOWER": {"IN": ["oggi", "stamattina", "stamani", "stasera", "stanotte"]}}]])
        self.matcher.add("TEMP_RECENT", [
            [{"LOWER": {"IN": ["ieri", "altroieri"]}}],
            [{"LOWER": "questa"}, {"LOWER": "settimana"}],
            [{"LEMMA": {"IN": ["pochi", "qualche", "alcuni"]}}, {"LEMMA": "giorno"}, {"LOWER": "fa"}],
            [{"LEMMA": "settimana"}, {"LEMMA": "scorso"}],
            [{"LEMMA": "scorso"}, {"LEMMA": "settimana"}],
        ])
        self.matcher.add("TEMP_DAYS_AGO", [
            [num_t, {"LEMMA": "giorno"}, {"LOWER": "fa"}],
            [wnum_t, {"LEMMA": "giorno"}, {"LOWER": "fa"}],
        ])
        self.matcher.add("TEMP_PAST_LONG", [
            [num_t, {"LEMMA": {"IN": ["settimana", "mese", "anno"]}}, {"LOWER": "fa"}],
            [wnum_t, {"LEMMA": {"IN": ["settimana", "mese", "anno"]}}, {"LOWER": "fa"}],
        ])
        self.matcher.add("TEMP_CALENDAR_WORDS", [
            [num_t, {"LOWER": {"IN": list(self.MONTHS_IT.keys())}}, {"LIKE_NUM": True, "OP": "?"}],
        ])
        self.matcher.add("HABITUAL_MARKER", [
            [{"LOWER": {"IN": ["sempre", "spesso", "solitamente", "abitualmente", "continuamente"]}}],
            [{"LOWER": "di"}, {"LOWER": "solito"}],
            [{"LOWER": "ogni"}, {"LEMMA": {"IN": ["volta", "giorno", "settimana", "mese", "anno"]}}],
        ])
        self.matcher.add("SEMANTIC_OR_OMISSION_MARKER", [
            [{"LEMMA": "venire"}, {"LOWER": "in"}, {"LOWER": "mente"}],
            [{"LOWER": "secondo"}, {"LOWER": "me"}],
            [{"LOWER": "non"}, {"LEMMA": "ricordare"}],
        ])

    def _parse_num(self, txt: str) -> int | None:
        tl = txt.strip().lower()
        return int(tl) if tl.isdigit() else self.WORD_NUMS.get(tl)

    def _parse_slash_date(self, txt: str) -> date | None:
        for sep in ["/", "-"]:
            parts = txt.strip().split(sep)
            if len(parts) == 3 and all(p.isdigit() for p in parts):
                d, m, y = int(parts[0]), int(parts[1]), int(parts[2])
                if y < 100:
                    y += 2000
                try:
                    return date(y, m, d)
                except ValueError:
                    return None
        return None

    def _build_anew_lexicon(self, csv_path: str) -> dict:
        if not os.path.exists(csv_path):
            return {}
        df = pd.read_csv(csv_path)
        df.columns = [c.strip() for c in df.columns]
        lex = {}
        for _, row in df.dropna(subset=["Ita_Word", "M_Val", "M_Aro"]).iterrows():
            w = str(row["Ita_Word"]).strip().lower()
            entry = {"M_Val": float(row["M_Val"]), "M_Aro": float(row["M_Aro"]), "M_Dom": float(row.get("M_Dom", 5.0))}
            lex[w] = entry
            if w.endswith("o") and len(w) > 4:
                for suf in ["a", "i", "e"]:
                    lex.setdefault(w[:-1] + suf, entry)
            doc = self.nlp(w)
            if len(doc) == 1:
                lex.setdefault(doc[0].lemma_.strip().lower(), entry)
        return lex

    def analyze_text_full(self, text: str, session_date: date | str, pred_result: dict, cue_val: float | None = None) -> dict:
        ref_date = datetime.strptime(str(session_date)[:10], "%Y-%m-%d").date() if isinstance(session_date, str) else session_date
        doc = self.nlp(text)
        matches = self.matcher(doc)

        date_candidates, habitual_phrases, semantic_phrases = [], [], []
        for tok in doc:
            pd_d = self._parse_slash_date(tok.text)
            if pd_d:
                date_candidates.append((pd_d, tok.text.strip()))

        for match_id, start, end in matches:
            rule = self.nlp.vocab.strings[match_id]
            span = doc[start:end]
            phr = span.text.strip()
            if rule == "TEMP_FUTURE":
                n = self._parse_num(span[1].text) if len(span) >= 2 else 1
                off = 2 if "dopodomani" in phr.lower() else (1 if "domani" in phr.lower() else (n or 1) * 7)
                date_candidates.append((ref_date + timedelta(days=off), phr))
            elif rule == "TEMP_TODAY":
                date_candidates.append((ref_date, phr))
            elif rule == "TEMP_RECENT":
                off = -1 if "ieri" in phr.lower() else (-7 if "scors" in span.lemma_.lower() else -3)
                date_candidates.append((ref_date + timedelta(days=off), phr))
            elif rule == "TEMP_DAYS_AGO":
                date_candidates.append((ref_date - timedelta(days=self._parse_num(span[0].text) or 1), phr))
            elif rule == "TEMP_PAST_LONG":
                n = self._parse_num(span[0].text) or 1
                mult = 7 if "settimana" in span.lemma_.lower() else (30 if "mese" in span.lemma_.lower() else 365)
                date_candidates.append((ref_date - timedelta(days=n * mult), phr))
            elif rule == "TEMP_CALENDAR_WORDS":
                d_n, m_n = self._parse_num(span[0].text), self.MONTHS_IT.get(span[1].text.lower())
                y_n = int(span[2].text) if len(span) == 3 and span[2].text.isdigit() else ref_date.year
                if d_n and m_n:
                    try:
                        date_candidates.append((date(y_n, m_n, d_n), phr))
                    except ValueError:
                        pass
            elif rule == "HABITUAL_MARKER":
                habitual_phrases.append(phr.lower())
            elif rule == "SEMANTIC_OR_OMISSION_MARKER":
                semantic_phrases.append(phr.lower())

        if not date_candidates:
            temporal_info = {"has_date": False, "extracted_date": "", "matched_phrase": "", "days_diff": None, "temporal_flag": "NESSUNA_DATA"}
        else:
            chosen_d, chosen_p = date_candidates[0]
            for d_obj, p_str in date_candidates:
                if (d_obj - ref_date).days > 0 or -7 <= (d_obj - ref_date).days <= 0:
                    chosen_d, chosen_p = d_obj, p_str
                    break
            diff = (chosen_d - ref_date).days
            t_flag = "FUTURO" if diff > 0 else ("TROPPO_RECENTE" if -7 <= diff <= 0 else "PASSATO_VALIDO")
            temporal_info = {"has_date": True, "extracted_date": chosen_d.isoformat(), "matched_phrase": chosen_p, "days_diff": int(diff), "temporal_flag": t_flag}

        tense_counts = {"past_punctual": 0, "past_imperfect": 0, "present": 0, "future": 0}
        for tok in doc:
            mt, mv = tok.morph.get("Tense"), tok.morph.get("VerbForm")
            if tok.pos_ == "VERB" and "Part" in mv and "Past" in mt:
                tense_counts["past_punctual"] += 1
            elif tok.pos_ in ["VERB", "AUX"] and "Fin" in mv:
                if "Past" in mt:
                    tense_counts["past_punctual"] += 1
                elif "Imp" in mt:
                    tense_counts["past_imperfect"] += 1
                elif "Fut" in mt:
                    tense_counts["future"] += 1
                elif "Pres" in mt and tok.pos_ == "VERB":
                    tense_counts["present"] += 1

        dominant_tense = max(tense_counts, key=tense_counts.get) if sum(tense_counts.values()) > 0 else "non_rilevato"
        tense_ita = {
            "past_punctual": "Passato puntuale",
            "past_imperfect": "Imperfetto",
            "present": "Presente",
            "future": "Futuro",
            "non_rilevato": "Non rilevato",
        }
        if temporal_info["temporal_flag"] == "NESSUNA_DATA" and (dominant_tense == "future" or (tense_counts["future"] > 0 and tense_counts["past_punctual"] == 0)):
            temporal_info["temporal_flag"] = "FUTURO"
            temporal_info["matched_phrase"] = "verbo al futuro"

        persons = sorted(set(e.text.strip() for e in doc.ents if e.label_ == "PER"))
        locations = sorted(set(e.text.strip() for e in doc.ents if e.label_ in ["LOC", "GPE"]))
        orgs = sorted(set(e.text.strip() for e in doc.ents if e.label_ == "ORG"))
        adjs = sorted(set(t.text.strip().lower() for t in doc if t.pos_ == "ADJ" and not t.is_stop and len(t.text.strip()) > 2))
        t_refs = [temporal_info["matched_phrase"]] if temporal_info["matched_phrase"] else []
        tot_det = len(persons) + len(locations) + len(orgs) + len(t_refs) + len(adjs)

        parts = []
        if persons: parts.append(f"Persone: {', '.join(persons)}")
        if locations: parts.append(f"Luoghi: {', '.join(locations)}")
        if t_refs: parts.append(f"Tempo: {', '.join(t_refs)}")
        if adjs: parts.append(f"Dettagli: {', '.join(adjs[:5])}")
        ner_info = {"ner_total_details": tot_det, "ner_entities_summary": " | ".join(parts) if parts else "Nessuna entità esplicita"}

        tokens = [t for t in doc if not t.is_punct and not t.is_space]
        matched_w, vals, aros, doms = [], [], [], []
        for idx, tok in enumerate(tokens):
            if tok.is_stop:
                continue
            surf, lem = tok.text.strip().lower(), tok.lemma_.strip().lower()
            entry = self.anew_lexicon.get(surf) or self.anew_lexicon.get(lem)
            if entry:
                neg = any(tokens[j].text.lower() in self.NEGATION_WORDS for j in range(max(0, idx - 3), idx))
                v_sc = (10.0 - entry["M_Val"]) if neg else entry["M_Val"]
                vals.append(v_sc)
                aros.append(entry["M_Aro"])
                doms.append(entry["M_Dom"])
                matched_w.append(f"{surf}{'[NEG]' if neg else ''}({v_sc:.1f})")

        emotion_info = {
            "anew_matched_count": len(vals),
            "anew_matched_words": "; ".join(matched_w),
            "narrative_mean_val": round(float(np.mean(vals)), 2) if vals else None,
            "narrative_mean_aro": round(float(np.mean(aros)), 2) if aros else None,
            "narrative_mean_dom": round(float(np.mean(doms)), 2) if doms else None,
            "valence_shift_vs_cue": round(float(np.mean(vals)) - float(cue_val), 2) if (vals and cue_val is not None) else None,
        }

        pred_label = pred_result["predicted_label"]
        explanation = (
            f"**Valutazione automatica:** `{pred_label}` ({pred_result['confidence']:.0%}, consenso {pred_result['fold_agreement']} fold) — "
            f"Tempo prevalente: *{tense_ita[dominant_tense]}* | Elementi rilevati: *{ner_info['ner_entities_summary']}*."
        )

        return {
            "temporal_info": temporal_info,
            "ner_info": ner_info,
            "emotion_info": emotion_info,
            "dominant_tense": tense_ita[dominant_tense],
            "explanation_text": explanation,
        }

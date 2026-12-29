import base64
import io
import json
import time
from datetime import datetime, date, timedelta
import pandas as pd
import requests
from config import STUDY_ARMS, ARM_CONFIG, SESSION_INTERVAL_DAYS, CONTROL_WAIT_DAYS


class GitHubPrivateDB:
    """
    Gestisce lettura e scrittura sicura su un repository GitHub PRIVATO
    tramite Personal Access Token, con retry automatico su conflitti SHA (HTTP 409).
    """
    def __init__(self, token: str, repo_full_name: str, branch: str = "main"):
        self.token = token
        self.repo = repo_full_name.strip()
        self.branch = branch
        self.base_url = f"https://api.github.com/repos/{self.repo}/contents"
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }

    def _get_file(self, path: str) -> tuple[bytes | None, str | None]:
        url = f"{self.base_url}/{path}?ref={self.branch}"
        resp = requests.get(url, headers=self.headers, timeout=20)
        if resp.status_code == 404:
            return None, None
        resp.raise_for_status()
        data = resp.json()
        content = base64.b64decode(data["content"])
        return content, data["sha"]

    def _put_file(self, path: str, raw_bytes: bytes, commit_msg: str, sha: str | None = None) -> bool:
        url = f"{self.base_url}/{path}"
        payload = {
            "message": commit_msg,
            "content": base64.b64encode(raw_bytes).decode("utf-8"),
            "branch": self.branch,
        }
        if sha:
            payload["sha"] = sha
        resp = requests.put(url, headers=self.headers, json=payload, timeout=30)
        if resp.status_code in (409, 422):
            return False  # Conflitto concorrente: il chiamante riproverà rileggendo lo SHA aggiornato
        resp.raise_for_status()
        return True

    def get_participant_profile(self, participant_id: str) -> dict | None:
        pid = participant_id.strip().upper()
        raw, _ = self._get_file(f"participants/{pid}/profile.json")
        if raw is None:
            return None
        return json.loads(raw.decode("utf-8"))

    def save_participant_profile(self, profile: dict, commit_msg: str = "Update participant profile"):
        pid = profile["participant_id"]
        path = f"participants/{pid}/profile.json"
        for attempt in range(4):
            _, sha = self._get_file(path)
            raw = json.dumps(profile, indent=2, ensure_ascii=False).encode("utf-8")
            if self._put_file(path, raw, f"{commit_msg} ({pid})", sha=sha):
                return
            time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Impossibile salvare il profilo per {pid} dopo 4 tentativi.")

    def register_new_participant(self, demographics: dict, pre_scores: dict) -> dict:
        """
        Controlla l'ultimo codice assegnato in registry/participants_index.csv,
        assegna PT-###-A / B (/ C) in modo strettamente alternato e salva profilo + T0.
        """
        index_path = "registry/participants_index.csv"
        today_str = date.today().isoformat()
        now_iso = datetime.now().isoformat(timespec="seconds")

        for attempt in range(5):
            raw_csv, sha = self._get_file(index_path)
            if raw_csv is None:
                df_idx = pd.DataFrame()
                next_num = 1
                arm = STUDY_ARMS[0]
            else:
                df_idx = pd.read_csv(io.BytesIO(raw_csv))
                next_num = len(df_idx) + 1
                if len(df_idx) == 0:
                    arm = STUDY_ARMS[0]
                else:
                    last_arm = str(df_idx.iloc[-1]["arm"]).strip().upper()
                    if last_arm in STUDY_ARMS:
                        next_pos = (STUDY_ARMS.index(last_arm) + 1) % len(STUDY_ARMS)
                        arm = STUDY_ARMS[next_pos]
                    else:
                        arm = STUDY_ARMS[(next_num - 1) % len(STUDY_ARMS)]

            pid = f"PT-{next_num:03d}-{arm}"
            arm_meta = ARM_CONFIG[arm]
            total_sess = arm_meta["total_sessions"]

            if arm == "C":
                init_status = "AWAITING_POST"
                next_due = (date.today() + timedelta(days=CONTROL_WAIT_DAYS)).isoformat()
            else:
                init_status = "IN_PROGRESS"
                next_due = today_str

            new_row = {
                "participant_id": pid,
                "seq_num": next_num,
                "arm": arm,
                "protocol": arm_meta["protocol"],
                "enrolled_at": now_iso,
                "status": init_status,
                "completed_sessions": 0,
                "total_sessions": total_sess,
                "next_indicative_date": next_due,
                **demographics,
                "T0_BDI2_total": pre_scores["BDI2"]["total"],
                "T0_RRS_total": pre_scores["RRS"]["total"],
                "T0_PCL5_total": pre_scores["PCL5"]["total"],
            }

            updated_df = pd.concat([df_idx, pd.DataFrame([new_row])], ignore_index=True)
            csv_bytes = updated_df.to_csv(index=False).encode("utf-8")

            if self._put_file(index_path, csv_bytes, f"Enroll {pid}", sha=sha):
                profile = {
                    "participant_id": pid,
                    "arm": arm,
                    "protocol": arm_meta["protocol"],
                    "enrolled_at": now_iso,
                    "status": init_status,
                    "completed_sessions": 0,
                    "total_sessions": total_sess,
                    "last_session_date": None,
                    "next_indicative_date": next_due,
                    "demographics": demographics,
                    "pre_assessment": pre_scores,
                    "post_assessment": None,
                }
                self.save_participant_profile(profile, commit_msg="Create initial profile")
                return profile

            time.sleep(0.6 * (attempt + 1))

        raise RuntimeError("Traffico simultaneo elevato durante la registrazione. Riprova tra pochi secondi.")

    def save_training_session(self, profile: dict, session_num: int, logs_list: list[dict]) -> dict:
        """Salva il CSV della sessione conclusa e aggiorna lo stato del partecipante."""
        pid = profile["participant_id"]
        session_path = f"participants/{pid}/session_{session_num}.csv"
        df_sess = pd.DataFrame(logs_list)
        csv_bytes = df_sess.to_csv(index=False).encode("utf-8")

        _, sha = self._get_file(session_path)
        self._put_file(session_path, csv_bytes, f"Save {pid} session {session_num}", sha=sha)

        today_d = date.today()
        profile["completed_sessions"] = session_num
        profile["last_session_date"] = today_d.isoformat()

        if session_num >= profile["total_sessions"]:
            profile["status"] = "AWAITING_POST"
            profile["next_indicative_date"] = today_d.isoformat()
        else:
            profile["status"] = "IN_PROGRESS"
            profile["next_indicative_date"] = (today_d + timedelta(days=SESSION_INTERVAL_DAYS)).isoformat()

        self.save_participant_profile(profile, commit_msg=f"Complete session {session_num}")
        self._sync_registry_status(profile)
        return profile

    def save_post_assessment(self, profile: dict, post_scores: dict) -> dict:
        """Salva i questionari finali T1 (BDI-II, RRS, PCL-5) e aggiorna la tabella comparativa Pre-Post."""
        pid = profile["participant_id"]
        profile["post_assessment"] = post_scores
        profile["status"] = "COMPLETED"
        profile["completed_at"] = datetime.now().isoformat(timespec="seconds")

        self.save_participant_profile(profile, commit_msg="Save T1 Post-Assessment")
        self._sync_registry_status(profile)

        # Aggiorna tabella riassuntiva outcome Pre vs Post
        outcomes_path = "registry/pre_post_outcomes.csv"
        t0 = profile["pre_assessment"]
        t1 = post_scores
        outcome_row = {
            "participant_id": pid,
            "arm": profile["arm"],
            "protocol": profile["protocol"],
            "enrolled_at": profile["enrolled_at"],
            "completed_at": profile["completed_at"],
            "completed_sessions": profile["completed_sessions"],
            "T0_BDI2": t0["BDI2"]["total"],
            "T1_BDI2": t1["BDI2"]["total"],
            "Delta_BDI2": t1["BDI2"]["total"] - t0["BDI2"]["total"],
            "T0_RRS": t0["RRS"]["total"],
            "T1_RRS": t1["RRS"]["total"],
            "Delta_RRS": t1["RRS"]["total"] - t0["RRS"]["total"],
            "T0_RRS_Brooding": t0["RRS"]["brooding"],
            "T1_RRS_Brooding": t1["RRS"]["brooding"],
            "T0_RRS_Reflection": t0["RRS"]["reflection"],
            "T1_RRS_Reflection": t1["RRS"]["reflection"],
            "T0_PCL5": t0["PCL5"]["total"],
            "T1_PCL5": t1["PCL5"]["total"],
            "Delta_PCL5": t1["PCL5"]["total"] - t0["PCL5"]["total"],
        }

        for attempt in range(4):
            raw_out, sha = self._get_file(outcomes_path)
            df_out = pd.read_csv(io.BytesIO(raw_out)) if raw_out else pd.DataFrame()
            df_out = pd.concat([df_out, pd.DataFrame([outcome_row])], ignore_index=True)
            if self._put_file(outcomes_path, df_out.to_csv(index=False).encode("utf-8"), f"Add outcome {pid}", sha=sha):
                break
            time.sleep(0.5 * (attempt + 1))

        return profile

    def _sync_registry_status(self, profile: dict):
        index_path = "registry/participants_index.csv"
        pid = profile["participant_id"]
        for attempt in range(4):
            raw_csv, sha = self._get_file(index_path)
            if raw_csv is None:
                return
            df_idx = pd.read_csv(io.BytesIO(raw_csv))
            mask = df_idx["participant_id"] == pid
            if mask.any():
                df_idx.loc[mask, "status"] = profile["status"]
                df_idx.loc[mask, "completed_sessions"] = profile["completed_sessions"]
                df_idx.loc[mask, "next_indicative_date"] = profile["next_indicative_date"]
                if self._put_file(index_path, df_idx.to_csv(index=False).encode("utf-8"), f"Sync {pid}", sha=sha):
                    return
            time.sleep(0.4 * (attempt + 1))

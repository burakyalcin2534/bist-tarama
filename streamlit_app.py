#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BIST Tarama Sistemi — Streamlit Community Cloud Mobil Web Uygulaması
--------------------------------------------------------------------
Paylaşılan `tarama_7_5.py` dosyasını HİÇBİR DEĞİŞİKLİK YAPMADAN (--cli)
çalıştırır, çıktısını canlı gösterir ve geçmiş taramaları SQLite + .txt
olarak saklar.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import re
import sqlite3
import subprocess
import sys
import time

try:
    import streamlit as st
except ImportError:
    st = None  # type: ignore


# =============================================================================
# SABİTLER & YOLLAR
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_NAME = "tarama_7_5.py"
SCRIPT_PATH = os.path.join(BASE_DIR, SCRIPT_NAME)
EXPECTED_SHA256 = "c0fa129a8950c958e89286f1e600e357c6d027240701e523c7b60f67b4dd2fda"

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(BASE_DIR, "data"))
ARCHIVE_DIR = os.path.join(DATA_DIR, "gecmis_taramalar")
DB_PATH = os.path.join(DATA_DIR, "tarama_gecmisi.db")
os.makedirs(ARCHIVE_DIR, exist_ok=True)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def compute_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text or "")


def parse_output_summary(raw_output: str) -> dict:
    clean = strip_ansi(raw_output)
    regime = "-"
    m_reg = re.search(r"Rejim:\s*[^\n]*?(BOĞA|AYI)", clean)
    if m_reg:
        regime = m_reg.group(1)

    stock_count = ""
    m_cnt = re.search(r"\|\s*(\d+)\s+Hisse\s*\|", clean)
    if m_cnt:
        stock_count = f"{m_cnt.group(1)} hisse"

    picks = []
    if "BUGÜN İŞLEM YOK" in clean:
        sniper_summary = "Sniper: İşlem Yok"
    else:
        for m in re.finditer(r"[🥇🥈]\s+([A-Z0-9]{3,10})\s+—\s+([^\n|]+)", clean):
            picks.append(m.group(1))
        sniper_summary = (
            "Sniper: " + ", ".join(dict.fromkeys(picks))
            if picks
            else "Çıktı kaydedildi"
        )

    parts = [p for p in [sniper_summary, f"Rejim: {regime}" if regime != "-" else "", stock_count] if p]
    return {
        "regime": regime,
        "summary": " | ".join(parts) if parts else "Tarama tamamlandı",
    }


# =============================================================================
# SQLITE GEÇMİŞ VERİTABANI
# =============================================================================
class ScanHistoryDB:
    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    started_at TEXT NOT NULL,
                    finished_at TEXT NOT NULL,
                    duration_sec REAL NOT NULL,
                    status TEXT NOT NULL,
                    exit_code INTEGER,
                    regime TEXT,
                    summary TEXT,
                    script_sha256 TEXT,
                    output_text TEXT NOT NULL,
                    archive_file TEXT
                )
                """
            )
            conn.commit()

    def add_scan(
        self, started_at, finished_at, duration_sec, status,
        exit_code, regime, summary, script_sha256, output_text, archive_file
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO scans (
                    started_at, finished_at, duration_sec, status, exit_code,
                    regime, summary, script_sha256, output_text, archive_file
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    started_at, finished_at, round(duration_sec, 1), status,
                    exit_code, regime, summary, script_sha256, output_text, archive_file
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_scans(self, search_query: str = "") -> list:
        q = (search_query or "").strip()
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            if q:
                like = f"%{q}%"
                rows = conn.execute(
                    """
                    SELECT id, started_at, finished_at, duration_sec, status,
                           exit_code, regime, summary, archive_file
                    FROM scans
                    WHERE started_at LIKE ? OR summary LIKE ? OR status LIKE ? OR output_text LIKE ?
                    ORDER BY id DESC
                    """,
                    (like, like, like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, started_at, finished_at, duration_sec, status,
                           exit_code, regime, summary, archive_file
                    FROM scans
                    ORDER BY id DESC
                    """
                ).fetchall()
            return [dict(r) for r in rows]

    def get_scan(self, scan_id: int) -> dict | None:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
            return dict(row) if row else None

    def delete_scan(self, scan_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM scans WHERE id = ?", (scan_id,))
            conn.commit()
            return cur.rowcount > 0


# =============================================================================
# STREAMLIT MOBİL ARAYÜZÜ
# =============================================================================
def _get_configured_pin() -> str:
    try:
        if "APP_PIN" in st.secrets:
            return str(st.secrets["APP_PIN"]).strip()
    except Exception:
        pass
    return os.environ.get("APP_PIN", "").strip()


def run_app():
    st.set_page_config(
        page_title="BIST Tarama Sistemi",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 2rem; max-width: 1050px; }
        div.stButton > button[kind="primary"] {
            min-height: 52px; font-size: 17px; font-weight: 700; border-radius: 10px;
        }
        pre { font-size: 12px !important; line-height: 1.4 !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # İsteğe bağlı PIN kilidi
    pin = _get_configured_pin()
    if pin and not st.session_state.get("pin_ok", False):
        st.title("🔒 BIST Tarama Girişi")
        entered = st.text_input("PIN Kodu", type="password", placeholder="PIN kodunuzu girin")
        if st.button("Giriş Yap", type="primary", use_container_width=True):
            if entered.strip() == pin:
                st.session_state["pin_ok"] = True
                st.rerun()
            else:
                st.error("PIN kodu hatalı.")
        st.stop()

    db = ScanHistoryDB(DB_PATH)

    st.title("📈 BIST Tarama Sistemi")

    # Kod bütünlüğü doğrulaması
    if not os.path.exists(SCRIPT_PATH):
        st.error(f"`{SCRIPT_NAME}` dosyası bulunamadı!")
        st.stop()

    actual_sha = compute_sha256(SCRIPT_PATH)
    if actual_sha == EXPECTED_SHA256:
        st.success(
            f"✅ Kod Bütünlüğü Doğrulandı: `{SCRIPT_NAME}` (SHA-256: `{actual_sha[:12]}…` — %100 değiştirilmemiş)"
        )
    else:
        st.warning(f"⚠️ `{SCRIPT_NAME}` hash değeri orijinalden farklı (`{actual_sha[:12]}…`).")

    tab_scan, tab_hist, tab_cmp = st.tabs(
        ["🚀 Tarama", "📚 Geçmiş Taramalar", "⚖️ Karşılaştır"]
    )

    # ── SEKME 1: TARAMA ──────────────────────────────────────────────────────
    with tab_scan:
        start_clicked = st.button(
            "🚀 TARAMAYI BAŞLAT",
            type="primary",
            use_container_width=True,
        )

        status_box = st.empty()
        output_box = st.empty()

        if start_clicked:
            started_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            t0 = time.time()
            lines = [
                f">>> Başlatılıyor: python -u {SCRIPT_NAME} --cli (değiştirilmemiş kod)",
                f">>> Başlangıç  : {started_at}",
                f">>> SHA-256    : {actual_sha}",
                "═" * 78,
            ]
            status_box.info("⏳ Tarama çalışıyor — çıktı canlı olarak güncelleniyor...")
            output_box.code("\n".join(lines), language=None)

            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUTF8"] = "1"
            env["PYTHONUNBUFFERED"] = "1"

            exit_code = -1
            last_flush = 0.0
            try:
                proc = subprocess.Popen(
                    [sys.executable, "-u", SCRIPT_PATH, "--cli"],
                    cwd=DATA_DIR,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                )
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    lines.append(strip_ansi(raw_line.rstrip("\r\n")))
                    now = time.time()
                    if now - last_flush >= 0.6:
                        last_flush = now
                        el = int(now - t0)
                        status_box.info(
                            f"⏳ Tarama çalışıyor... ⏱️ {el // 60:02d}:{el % 60:02d} ({len(lines)} satır)"
                        )
                        output_box.code("\n".join(lines[-250:]), language=None)
                proc.wait()
                exit_code = int(proc.returncode or 0)
            except Exception as exc:
                lines.append(f"❌ Çalıştırma hatası: {exc}")
                exit_code = -1

            duration = time.time() - t0
            finished_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            status = "Tamamlandı" if exit_code == 0 else f"Hata ({exit_code})"
            full_text = "\n".join(lines)
            parsed = parse_output_summary(full_text)

            os.makedirs(ARCHIVE_DIR, exist_ok=True)
            fname = f"tarama_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.txt"
            arch_path = os.path.join(ARCHIVE_DIR, fname)
            try:
                with open(arch_path, "w", encoding="utf-8") as f:
                    f.write(full_text)
            except Exception:
                arch_path = ""

            new_id = db.add_scan(
                started_at, finished_at, duration, status, exit_code,
                parsed["regime"], parsed["summary"], actual_sha, full_text, arch_path
            )
            st.session_state["last_output"] = full_text
            st.session_state["last_label"] = f"Kayıt #{new_id} ({started_at}) — {parsed['summary']}"

            dur_i = int(duration)
            if status == "Tamamlandı":
                status_box.success(
                    f"✅ Tarama tamamlandı (Kayıt #{new_id} | Süre: {dur_i // 60:02d}:{dur_i % 60:02d}) — {parsed['summary']}"
                )
            else:
                status_box.error(f"❌ Tarama {status} (Kayıt #{new_id})")
            output_box.code(full_text, language=None)

        elif st.session_state.get("last_output"):
            status_box.caption(f"Son gösterilen tarama: {st.session_state.get('last_label', '')}")
            output_box.code(st.session_state["last_output"], language=None)
        else:
            status_box.caption("Hazır — Taramayı başlatmak için yukarıdaki butona dokunun.")

        if st.session_state.get("last_output"):
            st.download_button(
                "📥 Son Çıktıyı .txt İndir",
                data=st.session_state["last_output"].encode("utf-8"),
                file_name=f"bist_tarama_{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M')}.txt",
                mime="text/plain",
                use_container_width=True,
            )

    # ── SEKME 2: GEÇMİŞ TARAMALAR ────────────────────────────────────────────
    with tab_hist:
        q = st.text_input("🔎 Geçmişte Ara", placeholder="Tarih, hisse kodu (örn. THYAO) veya özet...")
        rows = db.list_scans(q)
        if not rows:
            st.info("Henüz kayıtlı geçmiş tarama yok.")
        else:
            opts = {
                f"#{r['id']} | {r['started_at']} | {r['status']} ({int(r['duration_sec']//60)}:{int(r['duration_sec']%60):02d}) | {r['summary']}": r["id"]
                for r in rows
            }
            chosen_lbl = st.selectbox("Kayıt Seçin", list(opts.keys()))
            chosen_id = opts[chosen_lbl]
            rec = db.get_scan(chosen_id)
            if rec:
                c1, c2 = st.columns(2)
                with c1:
                    st.download_button(
                        "📥 Seçili Kaydı .txt İndir",
                        data=(rec["output_text"] or "").encode("utf-8"),
                        file_name=f"bist_tarama_{rec['id']}.txt",
                        mime="text/plain",
                        use_container_width=True,
                    )
                with c2:
                    if st.button("🗑️ Seçili Kaydı Sil", use_container_width=True):
                        db.delete_scan(chosen_id)
                        if rec.get("archive_file") and os.path.exists(rec["archive_file"]):
                            try:
                                os.remove(rec["archive_file"])
                            except Exception:
                                pass
                        st.rerun()

                filter_line = st.text_input("Çıktı içinde satır filtrele (isteğe bağlı)", placeholder="örn. THYAO veya SNIPER")
                out_text = rec["output_text"] or ""
                if filter_line.strip():
                    matched = [ln for ln in out_text.splitlines() if filter_line.lower() in ln.lower()]
                    st.caption(f"{len(matched)} eşleşen satır")
                    st.code("\n".join(matched) if matched else "Eşleşme bulunamadı.", language=None)
                else:
                    st.code(out_text, language=None)

    # ── SEKME 3: KARŞILAŞTIR ─────────────────────────────────────────────────
    with tab_cmp:
        all_rows = db.list_scans()
        if len(all_rows) < 2:
            st.info("Karşılaştırma yapabilmek için geçmişte en az 2 tarama kaydı olmalıdır.")
        else:
            labels = [f"#{r['id']} | {r['started_at']} | {r['summary']}" for r in all_rows]
            id_map = {lbl: r["id"] for lbl, r in zip(labels, all_rows)}
            col_a, col_b = st.columns(2)
            with col_a:
                lbl_a = st.selectbox("1. Tarama", labels, index=1, key="cmp_a")
            with col_b:
                lbl_b = st.selectbox("2. Tarama", labels, index=0, key="cmp_b")
            rec_a = db.get_scan(id_map[lbl_a])
            rec_b = db.get_scan(id_map[lbl_b])
            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader(lbl_a)
                st.code((rec_a or {}).get("output_text", ""), language=None)
            with c_right:
                st.subheader(lbl_b)
                st.code((rec_b or {}).get("output_text", ""), language=None)


if __name__ == "__main__" and st is not None:
    run_app()

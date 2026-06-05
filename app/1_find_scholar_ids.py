"""
Scholar ID Finder - Dosen Universitas Kristen Petra
====================================================
Hanya mengambil Scholar ID dari setiap dosen, tanpa scrape paper sama sekali.
Hasilnya disimpan ke output/scholar_ids.csv untuk dipakai scraper berikutnya.

INPUT : output/dosen_dedup.csv
OUTPUT: output/scholar_ids.csv
        output/no_profile_ids.txt
        output/checkpoint_ids.json

CARA PAKAI:
    python find_scholar_ids.py
    python find_scholar_ids.py --limit 10       # test N dosen pertama
    python find_scholar_ids.py --reset          # mulai dari awal (hapus checkpoint)
"""

import argparse
import csv
import json
import logging
import os
import random
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.common.exceptions import WebDriverException

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────────────────────────────────────
INPUT_CSV        = "output/dosen_dedup.csv"
OUTPUT_DIR       = "output"
OUTPUT_CSV       = f"{OUTPUT_DIR}/scholar_ids.csv"
NO_PROFILE_FILE  = f"{OUTPUT_DIR}/no_profile_ids.txt"
CHECKPOINT_FILE  = f"{OUTPUT_DIR}/checkpoint_ids.json"

# SCHOLAR_SEARCH   = "https://scholar.google.com/scholar?hl=en&q={query}"
SCHOLAR_SEARCH   = "https://scholar.google.com/scholar?hl=id&as_sdt=0%2C5&q={query}&btnG="

DELAY_MIN        = 8
DELAY_MAX        = 15
# ─────────────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{OUTPUT_DIR}/find_ids.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# =============================================================================
# UTILITAS
# =============================================================================

def sleep_random(mn=DELAY_MIN, mx=DELAY_MAX):
    t = random.uniform(mn, mx)
    log.info(f"  Tunggu {t:.1f}s...")
    time.sleep(t)


def load_csv(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_checkpoint() -> dict:
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"done": {}, "last_updated": None}
    # done = { "nama_dosen": "scholar_id_atau_NOT_FOUND" }


def save_checkpoint(cp: dict):
    cp["last_updated"] = datetime.now().isoformat()
    with open(CHECKPOINT_FILE, "w", encoding="utf-8") as f:
        json.dump(cp, f, ensure_ascii=False, indent=2)


def append_result(row: dict):
    """Tulis satu baris ke scholar_ids.csv."""
    fieldnames = ["nama_dosen", "jurusan", "posisi", "scholar_id", "scholar_profile_url", "found_at"]
    file_exists = os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def log_no_profile(nama: str, jurusan: str, reason: str = ""):
    with open(NO_PROFILE_FILE, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().isoformat()} | {jurusan} | {nama} | {reason}\n")


# =============================================================================
# NAME MATCHING
# =============================================================================

def _normalize(name: str) -> list[str]:
    n = unicodedata.normalize("NFD", name)
    n = "".join(c for c in n if unicodedata.category(c) != "Mn")
    return n.lower().replace(".", "").replace(",", "").split()


def is_name_match(nama_csv: str, nama_profile: str, threshold: float = 0.4) -> bool:
    if not nama_profile:
        return False
    toks_csv     = _normalize(nama_csv)
    toks_profile = _normalize(nama_profile)
    set_csv      = set(toks_csv)

    if len(toks_csv) == 1:
        return set_csv == set(toks_profile)

    expanded = []
    for tok in toks_profile:
        if 2 <= len(tok) <= 4 and tok not in set_csv:
            initials = {t[0] for t in toks_csv}
            if all(ch in initials for ch in tok):
                expanded.extend(list(tok))
            else:
                expanded.append(tok)
        else:
            expanded.append(tok)
    set_exp = set(expanded)

    def matched(tc: str) -> bool:
        if tc in set_exp:
            return True
        if len(tc) <= 2:                                 
            return any(t.startswith(tc) for t in set_exp)
        return tc[0] in set_exp

    hits  = [tc for tc in toks_csv if matched(tc)]
    ratio = len(hits) / len(toks_csv)

    if len(toks_csv) == 2:
        return len(hits) == 2
    return ratio >= threshold and matched(toks_csv[-1])


# =============================================================================
# DRIVER
# =============================================================================

def create_driver() -> uc.Chrome:
    options = uc.ChromeOptions()
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--window-size=1280,900")
    options.add_argument("--lang=en-US")
    options.add_argument(
        "--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
    driver = uc.Chrome(options=options, use_subprocess=True)
    driver.set_page_load_timeout(30)
    return driver


# =============================================================================
# CARI SCHOLAR ID
# =============================================================================

def find_scholar_id(driver: uc.Chrome, nama_dosen: str, nama_variants: str = "") -> tuple[str, str]:
    """
    Cari Scholar ID untuk satu dosen.
    Urutan pencarian:
      1. "{nama} petra"          ← query utama
      2. "{nama}" tanpa petra    ← fallback jika tidak ketemu, validasi affiliasi tetap ketat
      3. "{variant} petra"       ← fallback nama variant (satu per satu)
      4. "{variant}" tanpa petra ← fallback variant tanpa petra

    Return: (scholar_id, profile_url) — keduanya "" kalau tidak ketemu.
    """
    # Susun pasangan (nama, pakai_petra) yang akan dicoba berurutan
    queries_to_try: list[tuple[str, bool]] = []

    # Nama utama: dengan petra, lalu tanpa petra
    queries_to_try.append((nama_dosen, True))
    queries_to_try.append((nama_dosen, False))

    # Nama variant: masing-masing dengan petra lalu tanpa petra
    for v in (nama_variants or "").split(" | "):
        v = v.strip()
        if v and v != nama_dosen:
            queries_to_try.append((v, True))
            queries_to_try.append((v, False))

    for attempt, (nama, pakai_petra) in enumerate(queries_to_try, 1):
        suffix = " petra" if pakai_petra else ""
        label  = f"'{nama}{suffix}'"

        if attempt == 1:
            log.info(f"  [Query 1] {label}")
        elif not pakai_petra and nama == nama_dosen and attempt == 2:
            log.info(f"  [Fallback] Coba tanpa 'petra': {label}")
            sleep_random(3, 6)
        else:
            log.info(f"  [Fallback] Coba: {label}")
            sleep_random(3, 6)

        query = f"{nama}{suffix}"
        url   = SCHOLAR_SEARCH.format(query=query.replace(" ", "+"))
        log.info(f"  GET {url}")

        try:
            driver.get(url)
        except WebDriverException as e:
            log.warning(f"  Load gagal: {e}")
            continue

        time.sleep(random.uniform(2, 4))

        # Deteksi CAPTCHA / block
        cur = driver.current_url.lower()
        if "sorry" in cur or "captcha" in cur:
            log.warning("  CAPTCHA! Tunggu 60s...")
            time.sleep(60)
            continue

        # ── Ambil semua profile card dari hasil pencarian ──
        # Selector utama: h4.gs_rt2 a[href*="citations?user="]
        # Ini adalah link profil author yang muncul di samping hasil paper
        cards = driver.find_elements(
            By.CSS_SELECTOR, "h4.gs_rt2 a[href*='citations?user=']"
        )

        if not cards:
            # Fallback: cari semua link citations?user= yang bukan search
            all_links = driver.find_elements(
                By.CSS_SELECTOR, "a[href*='citations?user=']"
            )
            cards = [
                el for el in all_links
                if "view_op" not in (el.get_attribute("href") or "")
            ]

        if not cards:
            log.info(f"  Tidak ada profile card untuk {label}")
            continue

        for card in cards:
            href         = card.get_attribute("href") or ""
            nama_profile = card.text.strip()

            # Ambil Scholar ID dari href
            m = re.search(r"user=([^&]+)", href)
            if not m:
                continue
            scholar_id = m.group(1)

            # Bersihkan nama profile kalau kosong (coba ambil dari parent)
            if not nama_profile:
                try:
                    nama_profile = card.find_element(By.XPATH, "..").text.strip()
                except Exception:
                    pass

            log.info(f"  Kandidat: '{nama_profile}' | ID: {scholar_id}")

            if not is_name_match(nama, nama_profile):
                log.info(f"    ✗ Nama tidak cocok")
                continue

            # Cek affiliasi mengandung kata kunci Petra
            # Kalau query tanpa "petra", validasi affiliasi WAJIB lolos
            # (supaya tidak salah ambil orang lain yang kebetulan namanya sama)
            affil_ok   = False
            affil_text = ""
            try:
                parent     = card.find_element(By.XPATH, "../..")
                affil_text = parent.text.lower()
                affil_ok   = any(kw in affil_text for kw in ["petra", "surabaya", "pcu"])
            except Exception:
                # Tidak bisa cek elemen: loloskan hanya kalau query pakai petra
                # (ada konteks "petra" di query = sudah cukup filter)
                affil_ok = pakai_petra

            if not affil_ok:
                log.info(f"    ✗ Affiliasi tidak cocok: '{affil_text[:60]}'")
                continue

            # Bangun URL profil bersih
            profile_url = f"https://scholar.google.com/citations?user={scholar_id}"
            log.info(f"    ✓ Ditemukan! ID={scholar_id}")
            return scholar_id, profile_url

        log.info(f"  Tidak ada kandidat valid untuk {label}")

    return "", ""


# =============================================================================
# MAIN LOOP
# =============================================================================

def run(all_dosen: list[dict], limit: int = 0):
    cp     = load_checkpoint()
    driver = create_driver()

    target = all_dosen[:limit] if limit > 0 else all_dosen
    log.info(f"Total dosen yang akan diproses: {len(target)}")

    found = not_found = skipped = 0

    try:
        for i, dosen in enumerate(target, 1):
            nama    = dosen["nama_dosen"].strip()
            jurusan = dosen.get("jurusan", "")
            posisi  = dosen.get("posisi", "")
            key     = nama

            # Skip kalau sudah ada di checkpoint
            if key in cp["done"]:
                log.info(f"[{i}/{len(target)}] SKIP: {nama}")
                skipped += 1
                continue

            log.info(f"[{i}/{len(target)}] {nama}")

            scholar_id, profile_url = find_scholar_id(
                driver, nama, dosen.get("nama_variants", "")
            )

            if scholar_id:
                row = {
                    "nama_dosen":          nama,
                    "jurusan":             jurusan,
                    "posisi":              posisi,
                    "scholar_id":          scholar_id,
                    "scholar_profile_url": profile_url,
                    "found_at":            datetime.now().isoformat(),
                }
                append_result(row)
                cp["done"][key] = scholar_id
                found += 1
                log.info(f"  → Tersimpan: {scholar_id}")
            else:
                log_no_profile(nama, jurusan, "Tidak ditemukan")
                cp["done"][key] = "NOT_FOUND"
                not_found += 1
                log.info(f"  → Tidak ditemukan")

            save_checkpoint(cp)
            sleep_random()

    except KeyboardInterrupt:
        log.info("\nDihentikan. Jalankan lagi untuk melanjutkan dari checkpoint.")
    finally:
        driver.quit()

    log.info(f"\n=== Selesai ===")
    log.info(f"  Ditemukan  : {found}")
    log.info(f"  Tidak ada  : {not_found}")
    log.info(f"  Di-skip    : {skipped}")
    log.info(f"  Output     : {OUTPUT_CSV}")


def main():
    parser = argparse.ArgumentParser(description="Cari Scholar ID dosen Petra")
    parser.add_argument("--limit", type=int, default=0,
                        help="Jumlah dosen (0 = semua). Contoh: --limit 10")
    parser.add_argument("--reset", action="store_true",
                        help="Hapus checkpoint dan mulai dari awal")
    args = parser.parse_args()

    if args.reset and os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)
        log.info("Checkpoint dihapus.")

    all_dosen = load_csv(INPUT_CSV)
    log.info(f"Total dosen di CSV: {len(all_dosen)}")

    run(all_dosen, limit=args.limit)


if __name__ == "__main__":
    main()
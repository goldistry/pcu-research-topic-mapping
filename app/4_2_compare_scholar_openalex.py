"""
Perbandingan Paper Scholar vs OpenAlex — Universitas Kristen Petra
==================================================================
Input  : output/scholar/papers_dedup.csv   (dari scraper Scholar)
         data_publikasi_petra_*.csv         (dari OpenAlex)

Output : output/comparison/only_in_scholar.csv
         output/comparison/only_in_openalex.csv
         output/comparison/in_both.csv
         output/comparison/summary.txt

Metode matching: fuzzy title similarity (threshold 85)
Karena Scholar tidak punya DOI, matching dilakukan via judul yang
dinormalisasi (lowercase, strip punctuation) + Levenshtein ratio.

CARA PAKAI:
  pip install pandas rapidfuzz

  python compare_scholar_openalex.py
  python compare_scholar_openalex.py --scholar path/ke/scholar.csv --openalex path/ke/openalex.csv
  python compare_scholar_openalex.py --threshold 90   # lebih ketat
"""

import argparse
import csv
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz, process

# ─────────────────────────────────────────────────────────────────────────────
# KONFIGURASI DEFAULT
# ─────────────────────────────────────────────────────────────────────────────
SCHOLAR_CSV   = "output/scholar/papers_dedup.csv"
OPENALEX_CSV  = "output/openalex/data_publikasi_petra_20260429_2351.csv"
OUTPUT_DIR    = "output/comparison"

# Threshold similarity judul (0-100). 85 = cukup toleran untuk typo minor
FUZZY_THRESHOLD = 85

YEAR_MIN = 2021
YEAR_MAX = 2026
# ─────────────────────────────────────────────────────────────────────────────

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(f"{OUTPUT_DIR}/compare.log", encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# =============================================================================
# NORMALISASI JUDUL
# =============================================================================

def normalize_title(title: str) -> str:
    """Lowercase, hapus tanda baca, strip whitespace."""
    if not isinstance(title, str):
        return ""
    title = title.lower()
    title = re.sub(r"[^\w\s]", " ", title)   # hapus tanda baca
    title = re.sub(r"\s+", " ", title)        # collapse whitespace
    return title.strip()


# =============================================================================
# LOAD DATA
# =============================================================================

def load_scholar(path: str) -> pd.DataFrame:
    log.info(f"Load Scholar  : {path}")
    df = pd.read_csv(path, encoding="utf-8")

    # Pastikan kolom wajib ada
    required = {"judul", "tahun"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom Scholar tidak ditemukan: {missing}")

    df["tahun"] = pd.to_numeric(df["tahun"], errors="coerce")
    df = df[df["tahun"].between(YEAR_MIN, YEAR_MAX)].copy()
    df["judul_norm"] = df["judul"].apply(normalize_title)
    df = df[df["judul_norm"].str.len() > 0].reset_index(drop=True)

    log.info(f"  {len(df)} paper Scholar ({YEAR_MIN}-{YEAR_MAX})")
    return df


def load_openalex(path: str) -> pd.DataFrame:
    log.info(f"Load OpenAlex : {path}")
    df = pd.read_csv(path, encoding="utf-8")

    required = {"judul", "tahun"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Kolom OpenAlex tidak ditemukan: {missing}")

    df["tahun"] = pd.to_numeric(df["tahun"], errors="coerce")
    df = df[df["tahun"].between(YEAR_MIN, YEAR_MAX)].copy()
    df["judul_norm"] = df["judul"].apply(normalize_title)
    df = df[df["judul_norm"].str.len() > 0].reset_index(drop=True)

    log.info(f"  {len(df)} paper OpenAlex ({YEAR_MIN}-{YEAR_MAX})")
    return df


# =============================================================================
# FUZZY MATCHING
# =============================================================================

def run_matching(df_scholar: pd.DataFrame,
                 df_openalex: pd.DataFrame,
                 threshold: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Bandingkan setiap judul Scholar ke seluruh judul OpenAlex menggunakan
    rapidfuzz.process.extractOne (token_set_ratio — toleran terhadap urutan kata).

    Return: (only_scholar, only_openalex, in_both)
    """
    log.info(f"Mulai matching (threshold={threshold}) ...")
    t0 = time.time()

    openalex_norms = df_openalex["judul_norm"].tolist()

    matched_openalex_idx = set()   # index OpenAlex yang sudah di-match
    rows_both    = []
    rows_scholar = []

    total = len(df_scholar)
    for i, row_s in df_scholar.iterrows():
        if i % 200 == 0:
            log.info(f"  Progress: {i}/{total} Scholar diproses ...")

        result = process.extractOne(
            row_s["judul_norm"],
            openalex_norms,
            scorer=fuzz.token_set_ratio,
            score_cutoff=threshold,
        )

        if result:
            match_title, score, match_idx = result
            matched_openalex_idx.add(match_idx)

            row_alex = df_openalex.iloc[match_idx]
            rows_both.append({
                # — kolom Scholar
                "scholar_judul"         : row_s.get("judul", ""),
                "scholar_tahun"         : row_s.get("tahun", ""),
                "scholar_dosen"         : row_s.get("dosen_terlibat", ""),
                "scholar_jurusan"       : row_s.get("jurusan", "") if "jurusan" in row_s else "",
                # — kolom OpenAlex
                "openalex_paper_id"     : row_alex.get("paper_id", ""),
                "openalex_judul"        : row_alex.get("judul", ""),
                "openalex_tahun"        : row_alex.get("tahun", ""),
                "openalex_jurnal"       : row_alex.get("jurnal", ""),
                "openalex_doi"          : row_alex.get("doi", ""),
                "openalex_abstract"     : row_alex.get("abstract", ""),
                "openalex_abstract_status": row_alex.get("abstract_status", ""),
                "openalex_sitasi"       : row_alex.get("total_kutipan", ""),
                # — info matching
                "similarity_score"      : round(score, 1),
            })
        else:
            rows_scholar.append({
                "judul"          : row_s.get("judul", ""),
                "tahun"          : row_s.get("tahun", ""),
                "dosen_terlibat" : row_s.get("dosen_terlibat", ""),
                "scholar_ids"    : row_s.get("scholar_ids", ""),
            })

    # Paper OpenAlex yang tidak ter-match sama sekali
    rows_openalex = []
    for j, row_a in df_openalex.iterrows():
        if j not in matched_openalex_idx:
            rows_openalex.append({
                "paper_id"       : row_a.get("paper_id", ""),
                "judul"          : row_a.get("judul", ""),
                "tahun"          : row_a.get("tahun", ""),
                "penulis"        : row_a.get("penulis", ""),
                "jurnal"         : row_a.get("jurnal", ""),
                "doi"            : row_a.get("doi", ""),
                "abstract"       : row_a.get("abstract", ""),
                "abstract_status": row_a.get("abstract_status", ""),
                "total_kutipan"  : row_a.get("total_kutipan", ""),
            })

    elapsed = time.time() - t0
    log.info(f"Matching selesai dalam {elapsed:.1f}s")
    log.info(f"  Ada di KEDUANYA   : {len(rows_both)}")
    log.info(f"  Hanya di Scholar  : {len(rows_scholar)}")
    log.info(f"  Hanya di OpenAlex : {len(rows_openalex)}")

    return (
        pd.DataFrame(rows_scholar),
        pd.DataFrame(rows_openalex),
        pd.DataFrame(rows_both),
    )


# =============================================================================
# OUTPUT
# =============================================================================

def save_outputs(df_scholar: pd.DataFrame,
                 df_openalex: pd.DataFrame,
                 df_both: pd.DataFrame,
                 threshold: int,
                 n_scholar_total: int,
                 n_openalex_total: int):

    ts = datetime.now().strftime("%Y%m%d_%H%M")

    path_scholar  = f"{OUTPUT_DIR}/only_in_scholar.csv"
    path_openalex = f"{OUTPUT_DIR}/only_in_openalex.csv"
    path_both     = f"{OUTPUT_DIR}/in_both.csv"
    path_summary  = f"{OUTPUT_DIR}/summary.txt"

    df_scholar.to_csv(path_scholar,  index=False, encoding="utf-8-sig")
    df_openalex.to_csv(path_openalex, index=False, encoding="utf-8-sig")
    df_both.to_csv(path_both,        index=False, encoding="utf-8-sig")

    log.info(f"  Tersimpan: {path_scholar}")
    log.info(f"  Tersimpan: {path_openalex}")
    log.info(f"  Tersimpan: {path_both}")

    # Summary txt
    pct_both    = len(df_both)    / n_scholar_total * 100 if n_scholar_total else 0
    pct_scholar = len(df_scholar) / n_scholar_total * 100 if n_scholar_total else 0
    pct_alex    = len(df_openalex)/ n_openalex_total* 100 if n_openalex_total else 0

    # Hitung abstract coverage untuk in_both
    if not df_both.empty and "openalex_abstract" in df_both.columns:
        has_abstract = df_both["openalex_abstract"].notna() & (df_both["openalex_abstract"].str.strip() != "")
        abstract_pct = has_abstract.sum() / len(df_both) * 100
    else:
        abstract_pct = 0.0

    summary = f"""
=======================================================
PERBANDINGAN PAPER SCHOLAR vs OPENALEX — UK PETRA
=======================================================
Dijalankan  : {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Threshold   : {threshold}

INPUT
  Scholar total  : {n_scholar_total:>6} paper ({YEAR_MIN}-{YEAR_MAX})
  OpenAlex total : {n_openalex_total:>6} paper ({YEAR_MIN}-{YEAR_MAX})

HASIL MATCHING
  Ada di KEDUANYA        : {len(df_both):>6}  ({pct_both:.1f}% dari Scholar)
    → punya abstract     : {int(abstract_pct * len(df_both) / 100):>6}  ({abstract_pct:.1f}%)
  Hanya di Scholar       : {len(df_scholar):>6}  ({pct_scholar:.1f}% dari Scholar)
  Hanya di OpenAlex      : {len(df_openalex):>6}  ({pct_alex:.1f}% dari OpenAlex)

OUTPUT FILES
  {path_both}
  {path_scholar}
  {path_openalex}

INTERPRETASI UNTUK PROPOSAL
  Dataset utama BERTopic  → in_both.csv + only_in_openalex.csv
  (paper dengan abstract dari OpenAlex, punya DOI, bisa di-cross-validate)
  Paper only_in_scholar   → umumnya jurnal lokal/konferensi lokal tanpa DOI,
  tidak masuk corpus BERTopic tapi bisa di-acknowledge di bagian EDA.
=======================================================
""".strip()

    with open(path_summary, "w", encoding="utf-8") as f:
        f.write(summary)

    print("\n" + summary + "\n")
    log.info(f"  Summary : {path_summary}")


# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Bandingkan paper Scholar vs OpenAlex UK Petra"
    )
    parser.add_argument("--scholar",   default=SCHOLAR_CSV,   help="Path CSV Scholar")
    parser.add_argument("--openalex",  default=OPENALEX_CSV,  help="Path CSV OpenAlex")
    parser.add_argument("--threshold", type=int, default=FUZZY_THRESHOLD,
                        help="Fuzzy threshold 0-100 (default: 85)")
    args = parser.parse_args()

    if not os.path.exists(args.scholar):
        print(f"ERROR: File Scholar tidak ditemukan: {args.scholar}")
        return
    if not os.path.exists(args.openalex):
        print(f"ERROR: File OpenAlex tidak ditemukan: {args.openalex}")
        return

    df_scholar  = load_scholar(args.scholar)
    df_openalex = load_openalex(args.openalex)

    n_scholar  = len(df_scholar)
    n_openalex = len(df_openalex)

    only_scholar, only_openalex, in_both = run_matching(
        df_scholar, df_openalex, args.threshold
    )

    save_outputs(only_scholar, only_openalex, in_both,
                 args.threshold, n_scholar, n_openalex)


if __name__ == "__main__":
    main()
"""
openalex/fetch_openalex.py  (updated imports)

Perubahan dari versi sebelumnya:
  - Fungsi kategorikan_bahasa, analisis_distribusi_bahasa, filter_bilingual
    dipindah ke app/utils/language_utils.py
  - File ini sekarang import dari sana
  - Semua logika fetch tetap sama persis
"""

import os
import requests
import pandas as pd
import time
import sys
from datetime import datetime
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).resolve().parents[2]
OUTPUT_DIR = BASE_DIR / "data" / "publikasi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Import language utils dari app/utils/
sys.path.insert(0, str(BASE_DIR / "app" / "utils"))
from language_utils import (
    categorize_language,
    language_distribution_analysis,
    filter_by_category,
    apply_split_bilingual,
)

# ── Alias untuk backward compatibility ───────────────────────────────────────
def filter_bilingual(df: pd.DataFrame, kolom: str = "abstract") -> pd.DataFrame:
    """Wrapper — gunakan filter_by_kategori('Bilingual') dari language_utils."""
    return filter_by_category(df, "Bilingual", kolom)


# ─────────────────────────────────────────────
# 1. UTILITAS
# ─────────────────────────────────────────────

def get_openalex_id_from_ror(ror_id: str) -> str | None:
    """Mengonversi ROR ID menjadi OpenAlex Institution ID."""
    ror_only = ror_id.split("/")[-1]
    url = f"https://api.openalex.org/institutions?filter=ror:{ror_only}"
    response = requests.get(url)

    if response.status_code == 200:
        data = response.json()
        if data["results"]:
            full_id = data["results"][0]["id"]
            return full_id.split("/")[-1]
    return None


def reconstruct_abstract(inverted_index: dict | None) -> str | None:
    """Mengubah format Inverted Index OpenAlex menjadi teks abstrak utuh."""
    if not inverted_index:
        return None

    word_index = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            word_index[pos] = word

    return " ".join([word_index[i] for i in sorted(word_index.keys())])


# ─────────────────────────────────────────────
# 2. PENGAMBILAN DATA OPENALEX
# ─────────────────────────────────────────────

def fetch_all_publications(inst_id: str, year_from: int = 2020) -> list[dict]:
    all_results = []
    page = 1

    print(f"--- Memulai penarikan data untuk institusi ID: {inst_id} ---")

    while True:
        params = {
            "filter": f"institutions.id:{inst_id},publication_year:>{year_from}",
            "select": (
                "id,title,publication_year,publication_date,"
                "authorships,cited_by_count,abstract_inverted_index,"
                "doi,primary_location,biblio"
            ),
            "per_page": 200,
            "page": page,
        }

        response = requests.get("https://api.openalex.org/works", params=params)
        if response.status_code != 200:
            print(f"Error pada halaman {page}: {response.status_code}")
            break

        results = response.json().get("results", [])
        if not results:
            break

        all_results.extend(results)
        print(f"  Halaman {page} ditarik… total sementara: {len(all_results)}")
        page += 1
        time.sleep(0.5)

    print(f"Penarikan selesai. Total raw records: {len(all_results)}\n")
    return all_results


def transform_to_dataframe(raw_results: list[dict]) -> pd.DataFrame:
    processed_data = []

    for work in raw_results:
        raw_abstract  = work.get("abstract_inverted_index")
        clean_abstract = reconstruct_abstract(raw_abstract)

        final_abstract  = clean_abstract if clean_abstract else work.get("title")
        abstract_source = "OpenAlex" if clean_abstract else "Title_Fallback"

        authors     = ", ".join([a["author"]["display_name"] for a in work.get("authorships", [])])
        source_info = (work.get("primary_location") or {}).get("source") or {}

        processed_data.append({
            "paper_id":        work["id"].split("/")[-1],
            "judul":           work.get("title"),
            "penulis":         authors,
            "tahun":           work.get("publication_year"),
            "tgl_publikasi":   work.get("publication_date"),
            "total_kutipan":   work.get("cited_by_count", 0),
            "abstract":        final_abstract,
            "abstract_status": abstract_source,
            "doi":             work.get("doi"),
            "link_external":   (work.get("primary_location") or {}).get("landing_page_url"),
            "jurnal":          source_info.get("display_name"),
            "penerbit":        source_info.get("publisher"),
            "volume":          (work.get("biblio") or {}).get("volume"),
            "issue":           (work.get("biblio") or {}).get("issue"),
            "scraped_at":      datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })

    return pd.DataFrame(processed_data)


def save_dataframe(
    df: pd.DataFrame,
    prefix: str = "data_publikasi",
    output_dir: Path | None = None,
) -> Path:
    if output_dir is None:
        output_dir = OUTPUT_DIR

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = output_dir / f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
    df.to_csv(filename, index=False, encoding="utf-8")
    print(f"✅ File tersimpan: {filename}")
    return filename


# ─────────────────────────────────────────────
# 3. MAIN
# ─────────────────────────────────────────────

def main():
    ROR_ID    = "045e97x26"
    INST_ID   = "I114202661"
    YEAR_FROM = 2020

    resolved_id = get_openalex_id_from_ror(ROR_ID)
    if resolved_id:
        print(f"OpenAlex ID dari ROR '{ROR_ID}': {resolved_id}")
        INST_ID = resolved_id
    else:
        print(f"ROR tidak ditemukan, menggunakan INST_ID default: {INST_ID}")

    raw   = fetch_all_publications(INST_ID, year_from=YEAR_FROM)
    df    = transform_to_dataframe(raw)

    # Tambah kategori bahasa sebelum disimpan
    df    = language_distribution_analysis(df, kolom="abstract")
    fname = save_dataframe(df, prefix="data_publikasi_petra")

    print(f"\nTotal artikel unik: {len(df)}")
    fallback = (df["abstract_status"] == "Title_Fallback").sum()
    print(f"Artikel tanpa abstrak (fallback judul): {fallback}\n")

    df_bilingual = filter_bilingual(df, kolom="abstract")
    if not df_bilingual.empty:
        save_dataframe(df_bilingual, prefix="Kumpulan_Abstrak_Bilingual")
        print(f"Total abstrak bilingual: {len(df_bilingual)}")

    return df


if __name__ == "__main__":
    main()
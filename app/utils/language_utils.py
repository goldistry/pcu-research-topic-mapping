"""
utils/language_utils.py
Utilitas deteksi dan pemrosesan bahasa abstrak akademik.
Dipakai bersama oleh:
  - app/openalex/fetch_openalex.py
  - app/preprocessing/translation/translate.py
  - app/preprocessing/translation/validate_translation.py
"""

import re
import pandas as pd


# ─────────────────────────────────────────────
# category BAHASA
# ─────────────────────────────────────────────

def categorize_language(text: str | None) -> str:
    """
    Mengategorikan bahasa sebuah abstrak:
      - 'Bilingual'       : Mengandung marker 'abstrak' DAN 'abstract'
      - 'Murni Indo'      : Mengandung banyak stopword bahasa Indonesia
      - 'Inggris/Lainnya' : Selainnya
      - 'Kosong'          : Teks kosong / NaN
    """
    if pd.isna(text) or not str(text).strip():
        return "Kosong"

    text_lower = str(text).lower()

    if "abstrak" in text_lower and "abstract" in text_lower:
        return "Bilingual"

    kata_khas_indo = [" yang ", " dan ", " dengan ", " untuk ", " penelitian ", " ini "]
    if sum(1 for kata in kata_khas_indo if kata in text_lower) >= 2:
        return "Murni Indo"

    return "Inggris/Lainnya"


def language_distribution_analysis(df: pd.DataFrame, kolom: str = "abstract") -> pd.DataFrame:
    """
    Menambahkan kolom 'category_bahasa' ke DataFrame dan mencetak laporan distribusi.
    Mengembalikan DataFrame yang sudah ditambahkan kolomnya.
    """
    if kolom not in df.columns:
        raise ValueError(f"Kolom '{kolom}' tidak ada di DataFrame.")

    df = df.copy()
    df["category_bahasa"] = df[kolom].apply(categorize_language)
    distribusi = df["category_bahasa"].value_counts()

    total = df[kolom].notna().sum()
    murni_indo = distribusi.get("Murni Indo", 0)
    bilingual  = distribusi.get("Bilingual", 0)
    inggris    = distribusi.get("Inggris/Lainnya", 0)
    kosong     = distribusi.get("Kosong", 0)

    print("📊 DISTRIBUSI BAHASA ABSTRAK:")
    print(f"  Total abstrak tersedia       : {total}")
    print("-" * 48)
    print(f"  Murni Indo  (wajib translate) : {murni_indo:>5}  ({murni_indo/total*100:.1f}%)")
    print(f"  Bilingual   (perlu di-split)  : {bilingual:>5}  ({bilingual/total*100:.1f}%)")
    print(f"  Inggris     (siap pakai)      : {inggris:>5}  ({inggris/total*100:.1f}%)")
    print(f"  Kosong                        : {kosong:>5}")
    print("-" * 48)

    return df


def filter_by_category(df: pd.DataFrame, category: str, kolom: str = "abstract") -> pd.DataFrame:
    """
    Filter DataFrame berdasarkan category bahasa.
    category: 'Bilingual', 'Murni Indo', 'Inggris/Lainnya', 'Kosong'
    """
    if "category_bahasa" not in df.columns:
        df = language_distribution_analysis(df, kolom)
    return df[df["category_bahasa"] == category].copy()


# ─────────────────────────────────────────────
# SPLIT BILINGUAL
# ─────────────────────────────────────────────

# Pola marker yang umum ditemukan di paper bilingual PCU
_PATTERN_ABSTRACT_EN = re.compile(
    r"abstract\s*[:\-–—]?\s*(?:do\s+|are\s+|can\s+|the\s+|this\s+|an?\s+|\w)",
    re.IGNORECASE,
)
_PATTERN_ABSTRAK_ID = re.compile(
    r"abstrak\s*[:\-–—]?\s*(?:\w)",
    re.IGNORECASE,
)


def split_bilingual(text: str) -> dict[str, str]:
    if not isinstance(text, str):
        return {"indo": "", "english": ""}

    text_clean = text.strip()

    # Pattern lebih luas: tangkap ABSTRAK/Abstract dengan atau tanpa spasi sebelum teks
    matches_en = [(m.start(), "en") for m in re.finditer(
        r"\bABSTRACT\b|\bAbstract\b",
        text_clean
    )]
    matches_id = [(m.start(), "id") for m in re.finditer(
        r"\bABSTRAK\b|\bAbstrak\b",
        text_clean
    )]

    all_markers = sorted(matches_en + matches_id, key=lambda x: x[0])

    if len(all_markers) < 2:
        return {"indo": "", "english": ""}

    pos1, lang1 = all_markers[0]
    pos2, lang2 = all_markers[1]

    segment1 = text_clean[pos1:pos2].strip()
    segment2 = text_clean[pos2:].strip()

    # Bersihkan marker + pemisah: titik dua, dash, em dash, titik, spasi
    _clean = lambda s: re.sub(
        r"^(ABSTRACT|Abstract|abstract|ABSTRAK|Abstrak|abstrak)\s*[:\-–—\.]?\s*",
        "", s
    ).strip()

    segment1 = _clean(segment1)
    segment2 = _clean(segment2)

    if lang1 == "en":
        return {"english": segment1, "indo": segment2}
    else:
        return {"indo": segment1, "english": segment2}
    

def apply_split_bilingual(df: pd.DataFrame, kolom: str = "abstract") -> pd.DataFrame:
    """
    Tambahkan kolom 'abstract_indo' dan 'abstract_english' hasil split bilingual.
    Hanya memproses baris dengan category_bahasa == 'Bilingual'.
    """
    df = df.copy()

    splits = df[kolom].apply(split_bilingual)
    df["abstract_indo"]   = splits.apply(lambda x: x["indo"])
    df["abstract_english"] = splits.apply(lambda x: x["english"])

    n_success = (df["abstract_indo"].str.len() > 20).sum()
    print(f"  Split bilingual berhasil: {n_success} dari {len(df)} baris")

    return df
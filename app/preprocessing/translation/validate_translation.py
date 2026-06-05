"""
preprocessing/translation/validate_translation.py

Pipeline validasi kualitas terjemahan Gemini.

Cara kerja:
  1. Load CSV publikasi
  2. Tambah kolom kategori_bahasa (on-the-fly, tidak ubah file asli)
  3. Filter paper Bilingual
  4. Split abstrak → bagian Indo + bagian English (reference)
  5. Translate bagian Indo → English via Gemini
  6. Embed hasil terjemahan + reference pakai SPECTER2
  7. Hitung cosine similarity
  8. Simpan hasil + cetak laporan

Lokasi file  : app/preprocessing/translation/validate_translation.py
Output       : data/publikasi/validation_results_<timestamp>.csv
"""

import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
# Naik 3 level dari file ini → BASE_DIR
BASE_DIR = Path(__file__).resolve().parents[3]
UTILS_DIR = BASE_DIR / "app" / "utils"
sys.path.insert(0, str(UTILS_DIR))

from language_utils import (
    language_distribution_analysis,
    filter_by_category,
    apply_split_bilingual,
)

# ── Config ────────────────────────────────────────────────────────────────────
GEMINI_API_KEY = "AIzaSyDSck1idhWR2Tk58f2ugKurfPz7d0JakxE"
GEMINI_MODEL   = "gemini-3.1-flash-lite"

PATH_PUBLIKASI = BASE_DIR / "data" / "publikasi" / "data_publikasi_petra_20260529_1646.csv"
OUTPUT_DIR     = BASE_DIR / "data" / "publikasi"

# Threshold similarity — di atas ini dianggap terjemahan "bagus"
SIMILARITY_THRESHOLD = 0.85

# Berapa paper bilingual yang divalidasi (None = semua)
MAX_SAMPLES = None


# ── Gemini translate ──────────────────────────────────────────────────────────

def _init_gemini():
    from google import genai
    from google.genai import types as gtypes
    client = genai.Client(api_key=GEMINI_API_KEY)
    return client, gtypes


SYSTEM_PROMPT = """You are a professional academic translator specializing in scientific publications across all disciplines, including engineering, computer science, social sciences, design, architecture, and natural sciences. Your task is to translate Indonesian academic text (titles and abstracts) into English.

RULES:
1. Preserve all technical and domain-specific terminology accurately according to the field of study
2. Maintain the formal academic writing style and sentence structure
3. Do NOT add, remove, or interpret content — translate meaning faithfully
4. Keep proper nouns, abbreviations, acronyms, brand names, and method names as-is unless they have a standard English equivalent
5. Preserve numerical values, units of measurement, formulas, and citations exactly
6. Output ONLY the translated text — no explanations, notes, or comments
- For medical/epidemiological studies, prefer "association" over "relationship" when describing statistical correlations"""


def translate_abstract(client, gtypes, text: str, max_retries: int = 3) -> str:
    """Translate satu abstrak Indo → English via Gemini."""
    user_prompt = f"""Translate the following academic abstract from Indonesian to English.

ABSTRACT:
{text}

TRANSLATION:"""

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_prompt,
                config=gtypes.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.1,
                ),
            )
            return response.text.strip()

        except Exception as e:
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                wait = 20 * (attempt + 1)
                print(f"    [!] Quota habis. Retry {attempt+1}/{max_retries} dalam {wait}s...")
                time.sleep(wait)
            else:
                print(f"    [!] Error: {e}")
                return ""

    return ""


# ── SPECTER2 embedding ────────────────────────────────────────────────────────

def load_specter2():
    """Load SPECTER2 model. Download otomatis jika belum ada."""
    print("[SPECTER2] Loading model allenai/specter2_base ...")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("allenai/specter2_base")
    print("[SPECTER2] Model loaded.\n")
    return model


def embed_texts(model, texts: list[str]) -> np.ndarray:
    """Embed list of texts, return numpy array (n, dim)."""
    return model.encode(texts, show_progress_bar=True, batch_size=16)


# ── Similarity ────────────────────────────────────────────────────────────────

def compute_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Cosine similarity antara dua vektor 1D."""
    return float(cosine_similarity(vec_a.reshape(1, -1), vec_b.reshape(1, -1))[0][0])


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_validation():
    print("=" * 60)
    print("VALIDATION PIPELINE — GEMINI TRANSLATION QUALITY")
    print("=" * 60)

    # 1. Load data
    print("\n[1] Loading data...")
    df = pd.read_csv(PATH_PUBLIKASI)
    print(f"    Total paper: {len(df)}")

    # 2. Tambah kategori bahasa (on-the-fly)
    print("\n[2] Deteksi bahasa abstrak...")
    df = language_distribution_analysis(df, kolom="abstract")

    # 3. Filter bilingual
    print("\n[3] Filter Bilingual...")
    df_bil = filter_by_category(df, "Bilingual")
    print(f"    Total bilingual: {len(df_bil)}")

    if len(df_bil) == 0:
        print("❌ Tidak ada paper bilingual. Pipeline berhenti.")
        return

    # Sample jika MAX_SAMPLES di-set
    if MAX_SAMPLES and len(df_bil) > MAX_SAMPLES:
        df_bil = df_bil.sample(MAX_SAMPLES, random_state=42).reset_index(drop=True)
        print(f"    Diambil sample: {MAX_SAMPLES} paper")

    # 4. Split bilingual → indo + english
    print("\n[4] Split abstrak bilingual...")
    df_bil = apply_split_bilingual(df_bil, kolom="abstract")

    # Drop baris yang gagal split
    df_bil = df_bil[
        (df_bil["abstract_indo"].str.len() > 20) &
        (df_bil["abstract_english"].str.len() > 20)
    ].reset_index(drop=True)
    print(f"    Paper siap divalidasi: {len(df_bil)}")

    # 5. Translate Indo → English via Gemini
    print(f"\n[5] Translate {len(df_bil)} abstrak via Gemini...")
    client, gtypes = _init_gemini()
    gemini_translations = []

    for i, row in df_bil.iterrows():
        print(f"  [{i+1}/{len(df_bil)}] {str(row['judul'])[:55]}...")
        translated = translate_abstract(client, gtypes, row["abstract_indo"])
        gemini_translations.append(translated)
        time.sleep(2)

    df_bil["abstract_gemini_en"] = gemini_translations

    # Drop baris yang gagal translate
    df_bil = df_bil[df_bil["abstract_gemini_en"].str.len() > 20].reset_index(drop=True)
    print(f"    Berhasil ditranslate: {len(df_bil)}")

    # 6. Embedding dengan SPECTER2
    print("\n[6] Embedding dengan SPECTER2...")
    specter = load_specter2()

    print("  Embedding reference (English asli)...")
    emb_reference = embed_texts(specter, df_bil["abstract_english"].tolist())

    print("  Embedding hasil Gemini...")
    emb_gemini = embed_texts(specter, df_bil["abstract_gemini_en"].tolist())

    # 7. Hitung cosine similarity
    print("\n[7] Menghitung cosine similarity...")
    similarities = [
        compute_similarity(emb_gemini[i], emb_reference[i])
        for i in range(len(df_bil))
    ]
    df_bil["similarity_score"] = similarities

    # 8. Laporan
    scores = np.array(similarities)
    n_total  = len(scores)
    n_pass   = int((scores >= SIMILARITY_THRESHOLD).sum())
    n_fail   = n_total - n_pass

    print("\n" + "=" * 60)
    print("HASIL VALIDASI")
    print("=" * 60)
    print(f"  Total paper divalidasi : {n_total}")
    print(f"  Similarity threshold   : {SIMILARITY_THRESHOLD}")
    print("-" * 60)
    print(f"  Mean similarity  : {scores.mean():.4f}")
    print(f"  Median similarity: {np.median(scores):.4f}")
    print(f"  Min similarity   : {scores.min():.4f}")
    print(f"  Max similarity   : {scores.max():.4f}")
    print(f"  Std deviation    : {scores.std():.4f}")
    print("-" * 60)
    print(f"  ✅ Lulus (≥ {SIMILARITY_THRESHOLD}) : {n_pass:>4}  ({n_pass/n_total*100:.1f}%)")
    print(f"  ❌ Gagal (<  {SIMILARITY_THRESHOLD}) : {n_fail:>4}  ({n_fail/n_total*100:.1f}%)")
    print("=" * 60)

    # Tampilkan 5 terburuk
    df_sorted = df_bil.sort_values("similarity_score")
    print("\n⚠️  5 similarity terendah:")
    for _, row in df_sorted.head(5).iterrows():
        print(f"  {row['similarity_score']:.4f} | {str(row['judul'])[:60]}")

    # 9. Simpan hasil
    output_cols = [
        "paper_id", "judul", "penulis", "tahun", "jurnal",
        "abstract_indo", "abstract_english",
        "abstract_gemini_en", "similarity_score",
    ]
    output_cols = [c for c in output_cols if c in df_bil.columns]

    from datetime import datetime
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M")
    output_path = OUTPUT_DIR / f"validation_results_{timestamp}.csv"
    df_bil[output_cols].to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"\n✅ Hasil disimpan ke:\n   {output_path}")

    return df_bil


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    run_validation()
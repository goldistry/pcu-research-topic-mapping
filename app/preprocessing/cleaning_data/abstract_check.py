import pandas as pd

df = pd.read_csv(
    r"C:\KULIAH\SKRIPSI\pcu-research-topic-mapping\data\publikasi\data_publikasi_petra_20260529_1646.csv"
)

# --- 1. Distribusi abstract_status ---
print("=== Distribusi abstract_status ===")
print(df['abstract_status'].value_counts())
print()

# --- 2. Cek Title_Fallback per bahasa ---
print("=== Title_Fallback breakdown per bahasa ===")
fallback = df[df['abstract_status'] == 'Title_Fallback']
print(fallback['category_bahasa'].value_counts())
print(f"\nTotal Title_Fallback: {len(fallback)}")
print()

# --- 3. Cek apakah kolom abstract benar-benar kosong/NaN untuk Title_Fallback ---
print("=== Isi kolom 'abstract' pada Title_Fallback ===")
print(fallback['abstract'].isna().sum(), "baris NaN")
print((fallback['abstract'] == '').sum(), "baris string kosong")
print((fallback['abstract'] == 'Title_Fallback').sum(), "baris isi literal 'Title_Fallback'")
print()

# --- 4. Sample 5 Title_Fallback untuk inspeksi manual ---
print("=== Sample 5 Title_Fallback ===")
cols = ['paper_id', 'judul', 'abstract', 'abstract_status', 'category_bahasa', 'tahun']
print(fallback[cols].head(5).to_string())
print()

# --- 5. Distribusi tahun untuk Title_Fallback ---
print("=== Distribusi tahun Title_Fallback ===")
print(fallback['tahun'].value_counts().sort_index())
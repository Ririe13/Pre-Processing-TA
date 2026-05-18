"""
=============================================================
STEP 7 - STEMMING
=============================================================
Input  : output/06_stopword_removal.csv
Output : output/07_stemming.csv

Yang dilakukan:
  - Mengubah setiap token ke bentuk kata dasar
  - Menggunakan library Sastrawi (stemmer Bahasa Indonesia)
  - Kolom "final_text" berisi teks akhir siap pakai untuk modeling
=============================================================

Install dependency:
    pip install Sastrawi
"""

import ast
import pandas as pd
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# ============================================================
# KONFIGURASI
# ============================================================
INPUT_FILE   = "output/06_stopword_removal.csv"
OUTPUT_FILE  = "output/07_stemming.csv"
TOKEN_COLUMN = "after_stopword_str"   # Kolom list token dari step 6
# ============================================================

# Inisialisasi stemmer Sastrawi (dilakukan sekali di luar fungsi)
print("[INFO] Memuat Sastrawi stemmer...")
factory = StemmerFactory()
stemmer = factory.create_stemmer()
print("[INFO] Stemmer siap.\n")


def stem_tokens(tokens) -> list:
    if isinstance(tokens, str):
        try:
            tokens = ast.literal_eval(tokens)
        except Exception:
            tokens = tokens.split()
    if not isinstance(tokens, list):
        return []
    return [stemmer.stem(word) for word in tokens]


def main():
    print(f"[STEP 5 - STEMMING]")
    print(f"Input  : {INPUT_FILE}")
    print(f"Output : {OUTPUT_FILE}\n")

    df = pd.read_csv(INPUT_FILE, encoding="utf-8")

    if TOKEN_COLUMN not in df.columns:
        raise ValueError(
            f"Kolom '{TOKEN_COLUMN}' tidak ditemukan.\n"
            f"Kolom tersedia: {list(df.columns)}\n"
            f"Sesuaikan TOKEN_COLUMN di bagian KONFIGURASI."
        )

    total = len(df)
    print(f"Total data: {total} baris")
    print(f"Stemming sedang berjalan (mungkin butuh beberapa menit untuk data besar)...\n")

    results = []
    for i, tokens_raw in enumerate(df[TOKEN_COLUMN], start=1):
        if i % 500 == 0 or i == total:
            print(f"  → Proses {i}/{total} baris...")
        results.append(stem_tokens(tokens_raw))

    df["after_stemming"]     = results
    df["after_stemming_str"] = df["after_stemming"].apply(lambda x: str(x))

    # Teks final: gabung token hasil stemming menjadi string
    df["final_text"] = df["after_stemming"].apply(lambda x: " ".join(x))

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\n[PREVIEW] 3 contoh hasil stemming:")
    for i, row in df[[TOKEN_COLUMN, "after_stemming", "final_text"]].head(3).iterrows():
        before = ast.literal_eval(row[TOKEN_COLUMN]) if isinstance(row[TOKEN_COLUMN], str) else []
        print(f"  [{i+1}] Before     : {before}")
        print(f"       After      : {row['after_stemming']}")
        print(f"       Final Text : {row['final_text']}")
        print()

    print(f"[SELESAI] Disimpan ke: {OUTPUT_FILE} ({total} baris)")
    print(f"\nKolom 'final_text' → teks akhir siap digunakan untuk modeling/analisis.")


if __name__ == "__main__":
    main()
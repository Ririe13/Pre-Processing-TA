"""
=============================================================
STEP 5 - TOKENIZING
=============================================================
Input  : output/04_casefolding.csv
Output : output/05_tokenizing.csv

Yang dilakukan:
  - Memecah teks menjadi list token (kata per kata)
  - Disimpan sebagai string representasi list di CSV
=============================================================
"""

import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
INPUT_FILE  = "output/04_casefolding.csv"
OUTPUT_FILE = "output/05_tokenizing.csv"
TEXT_COLUMN = "case_folded"        # Kolom hasil step 2
# ============================================================


def tokenize(text: str) -> list:
    if not isinstance(text, str):
        return []
    return text.split()


def main():
    print(f"[STEP 3 - TOKENIZING]")
    print(f"Input  : {INPUT_FILE}")
    print(f"Output : {OUTPUT_FILE}\n")

    df = pd.read_csv(INPUT_FILE, encoding="utf-8")

    if TEXT_COLUMN not in df.columns:
        raise ValueError(
            f"Kolom '{TEXT_COLUMN}' tidak ditemukan.\n"
            f"Kolom tersedia: {list(df.columns)}\n"
            f"Sesuaikan TEXT_COLUMN di bagian KONFIGURASI."
        )

    total = len(df)
    print(f"Total data: {total} baris")

    df["tokens"] = df[TEXT_COLUMN].apply(tokenize)

    # Simpan list sebagai string agar kompatibel dengan CSV
    df["tokens_str"] = df["tokens"].apply(lambda x: str(x))

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\n[PREVIEW] 3 contoh hasil tokenizing:")
    for i, row in df[[TEXT_COLUMN, "tokens"]].head(3).iterrows():
        print(f"  [{i+1}] Text   : {row[TEXT_COLUMN]}")
        print(f"       Tokens : {row['tokens']}")
        print(f"       Jumlah : {len(row['tokens'])} token")
        print()

    avg_tokens = df["tokens"].apply(len).mean()
    print(f"Rata-rata token per teks : {avg_tokens:.1f}")
    print(f"[SELESAI] Disimpan ke: {OUTPUT_FILE} ({total} baris)")


if __name__ == "__main__":
    main()
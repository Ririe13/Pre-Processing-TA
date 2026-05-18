"""
=============================================================
STEP 4 - CASE FOLDING
=============================================================
Input  : output/03_cleaned.csv
Output : output/04_casefolding.csv

Yang dilakukan:
  - Mengubah seluruh teks menjadi huruf kecil (lowercase)
=============================================================
"""

import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
INPUT_FILE  = "output/03_cleaned.csv"
OUTPUT_FILE = "output/04_casefolding.csv"
TEXT_COLUMN = "cleaned"            # Kolom hasil step 1
# ============================================================


def case_folding(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return text.lower()


def main():
    print(f"[STEP 4 - CASE FOLDING]")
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

    df["case_folded"] = df[TEXT_COLUMN].apply(case_folding)

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\n[PREVIEW] 3 contoh hasil case folding:")
    for i, row in df[[TEXT_COLUMN, "case_folded"]].head(3).iterrows():
        print(f"  [{i+1}] Before : {row[TEXT_COLUMN]}")
        print(f"       After  : {row['case_folded']}")
        print()

    print(f"[SELESAI] Disimpan ke: {OUTPUT_FILE} ({total} baris)")


if __name__ == "__main__":
    main()
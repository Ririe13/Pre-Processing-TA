"""
=============================================================
STEP 3 - CLEANING
=============================================================
Input  : data/merged_afterTranslation.csv
Output : output/03_cleaned.csv

Yang dihapus:
  - URL (http/https/www)
  - Mention (@username) dan Hashtag (#tag)
  - Tag HTML (<br>, <p>, dst)
  - Karakter non-ASCII (emoji, simbol unicode)
  - Angka
  - Tanda baca / punctuation
  - Spasi berlebih
=============================================================
"""

import re
import pandas as pd

# ============================================================
# KONFIGURASI
# ============================================================
INPUT_FILE  = "data/merged_afterTranslation.csv"
OUTPUT_FILE = "output/03_cleaned.csv"
TEXT_COLUMN = "text_id"               # Sesuaikan dengan nama kolom teks
# ============================================================


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    # Hapus URL
    text = re.sub(r"http\S+|www\.\S+", "", text)

    # Hapus mention dan hashtag
    text = re.sub(r"@\w+|#\w+", "", text)

    # Hapus tag HTML
    text = re.sub(r"<[^>]+>", "", text)

    # Hapus karakter non-ASCII (emoji, simbol)
    text = text.encode("ascii", "ignore").decode("ascii")

    # Hapus angka
    text = re.sub(r"\d+", "", text)

    # Hapus tanda baca / punctuation
    text = re.sub(r"[^\w\s]", "", text)

    # Hapus underscore sisa
    text = re.sub(r"_", "", text)

    # Hapus spasi berlebih
    text = re.sub(r"\s+", " ", text).strip()

    return text


def main():
    print(f"[STEP 3 - CLEANING]")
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

    df["cleaned"] = df[TEXT_COLUMN].apply(clean_text)

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    print(f"\n[PREVIEW] 3 contoh hasil cleaning:")
    for i, row in df[[TEXT_COLUMN, "cleaned"]].head(3).iterrows():
        print(f"  [{i+1}] Original : {row[TEXT_COLUMN]}")
        print(f"       Cleaned  : {row['cleaned']}")
        print()

    print(f"[SELESAI] Disimpan ke: {OUTPUT_FILE} ({total} baris)")


if __name__ == "__main__":
    main()
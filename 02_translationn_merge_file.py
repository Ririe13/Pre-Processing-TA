import pandas as pd
import os

# ============================================================
# KONFIGURASI - Sesuaikan path file jika perlu
# ============================================================
FILES = [
    "output/01_lang_indonesian.csv",
    "output/01_lang_manual _after.csv",
    "output/01_lang_other.csv",
    "output/02_english_after_translation.csv",
]
OUTPUT_FILE = "data/merged_afterTranslation.csv"
# ============================================================

def merge_csv_files(file_list, output_file):
    dataframes = []

    for file in file_list:
        if not os.path.exists(file):
            print(f"[WARNING] File tidak ditemukan: {file} — dilewati.")
            continue

        df = pd.read_csv(file, encoding="utf-8")
        print(f"[OK] {file} → {len(df)} baris, {len(df.columns)} kolom")
        dataframes.append(df)

    if not dataframes:
        print("[ERROR] Tidak ada file yang berhasil dibaca. Proses dihentikan.")
        return

    # Gabung semua dataframe ke bawah
    merged = pd.concat(dataframes, ignore_index=True)
    print(f"\nTotal baris setelah merge : {len(merged)}")
    print(f"Total kolom               : {len(merged.columns)}")
    print(f"Kolom                     : {list(merged.columns)}")

    # Simpan hasil
    merged.to_csv(output_file, index=False, encoding="utf-8")
    print(f"\n[SELESAI] File hasil merge disimpan ke: {output_file}")

if __name__ == "__main__":
    merge_csv_files(FILES, OUTPUT_FILE)
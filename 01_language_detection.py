"""
============================================================
STEP 01: DETEKSI BAHASA & PEMISAHAN DATA
============================================================
Input  : data/dataset_merge.csv
Output :
  - output/01_lang_indonesian.csv  → baris bahasa Indonesia (dipertahankan)
  - output/01_lang_english.csv     → baris bahasa Inggris   (masuk terjemahan)
  - output/01_lang_other.csv       → baris bahasa lain      (referensi)
  - output/01_lang_manual.csv      → baris confidence < 0.5 (perlu cek manual)
  - output/01_after_langdetect.csv → semua baris + kolom lang & confidence

Kolom tambahan:
  - lang            : kode bahasa ISO (id, en, dll.)
  - lang_confidence : skor kepercayaan deteksi (0–1)

Catatan:
  - Menggunakan fastText lid.176.bin.
    Download otomatis jika belum ada.
  - Baris dengan lang_confidence < 0.5 dipisahkan ke file
    lang_manual SEBELUM pemisahan id/en/other, sehingga
    tidak ikut masuk ke file-file tersebut.
============================================================
"""

import os
import urllib.request
import fasttext
import pandas as pd

# ─────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────
INPUT_CSV       = "data/dataset_merge.csv"
TEXT_COL        = "text_merge"        # kolom teks yang akan dideteksi

# Threshold confidence — baris di BAWAH nilai ini → lang_manual
CONFIDENCE_THRESHOLD = 0.5

# Output
OUT_ALL         = "output/01_after_langdetect.csv"    # semua data + kolom lang
OUT_INDONESIAN  = "output/01_lang_indonesian.csv"     # hanya baris bahasa ID
OUT_ENGLISH     = "output/01_lang_english.csv"        # hanya baris bahasa EN
OUT_OTHER       = "output/01_lang_other.csv"          # baris bahasa lain
OUT_MANUAL      = "output/01_lang_manual.csv"         # confidence rendah → cek manual

MODEL_PATH      = "lid.176.bin"
MODEL_URL       = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"


# ─────────────────────────────────────────────
# DOWNLOAD MODEL JIKA BELUM ADA
# ─────────────────────────────────────────────
def ensure_model(path: str, url: str):
    if not os.path.exists(path):
        print(f"📥 Downloading FastText language detection model...")
        print(f"   URL : {url}")
        print(f"   Dest: {path}")
        urllib.request.urlretrieve(url, path)
        print("✅ Model berhasil di-download.")
    else:
        print(f"✅ Model sudah ada: {path}")


# ─────────────────────────────────────────────
# FUNGSI DETEKSI
# ─────────────────────────────────────────────
def detect_language(text: str, ft_model) -> tuple[str, float]:
    """
    Deteksi bahasa satu teks menggunakan fastText.
    Return: (lang_code, confidence)  contoh: ('id', 0.987)
    """
    if not isinstance(text, str) or len(text.strip()) < 3:
        return "unknown", 0.0
    try:
        clean = text.replace("\n", " ").replace("\r", " ").strip()
        labels, probs = ft_model.predict(clean, k=1)
        lang = labels[0].replace("__label__", "")
        conf = float(probs[0])
        return lang, round(conf, 4)
    except Exception:
        return "unknown", 0.0


# ─────────────────────────────────────────────
# UTILITAS I/O
# ─────────────────────────────────────────────
def load_data(path: str) -> pd.DataFrame:
    print(f"📂 Membaca data: {path}")
    return pd.read_csv(path)

def save_data(df: pd.DataFrame, path: str, label: str = ""):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"   💾 {label}Tersimpan → {path}  ({len(df)} baris)")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("STEP 01 – DETEKSI BAHASA & PEMISAHAN DATA")
    print("=" * 60)

    # 1. Pastikan model ada
    ensure_model(MODEL_PATH, MODEL_URL)

    # 2. Load model
    print("\n🔄 Memuat model fastText ...")
    ft_model = fasttext.load_model(MODEL_PATH)
    print("✅ Model siap.")

    # 3. Load dataset
    df = load_data(INPUT_CSV)
    print(f"📊 Total baris : {len(df)}")

    # 4. Deteksi bahasa
    print(f"\n🔍 Mendeteksi bahasa pada kolom '{TEXT_COL}' ...")
    results = df[TEXT_COL].apply(lambda x: detect_language(x, ft_model))
    df["lang"]            = results.apply(lambda r: r[0])
    df["lang_confidence"] = results.apply(lambda r: r[1])

    # 5. Tampilkan distribusi (semua baris)
    print("\n📋 Distribusi bahasa yang terdeteksi (semua baris):")
    dist = df["lang"].value_counts()
    for lang, count in dist.items():
        pct = count / len(df) * 100
        print(f"   {lang:<10} : {count:>5} baris  ({pct:.1f}%)")

    # 6. Simpan file lengkap (semua baris, sebelum pemisahan)
    print("\n💾 Menyimpan file output ...")
    save_data(df, OUT_ALL, "[Semua] ")

    # ─────────────────────────────────────────
    # 7. PISAHKAN: confidence rendah → manual
    #    Dilakukan PERTAMA agar tidak ikut masuk
    #    ke bucket id / en / other.
    # ─────────────────────────────────────────
    mask_low_conf = df["lang_confidence"] < CONFIDENCE_THRESHOLD

    df_manual = df[mask_low_conf].copy()
    df_high   = df[~mask_low_conf].copy()   # sisanya → dipilah normal

    save_data(df_manual, OUT_MANUAL, "[Manual] ")

    if len(df_manual) > 0:
        print(f"   ⚠️  {len(df_manual)} baris confidence < {CONFIDENCE_THRESHOLD}"
              f" → perlu cek manual")
        print(f"      Distribusi lang pada baris manual:")
        for lang, count in df_manual["lang"].value_counts().items():
            print(f"         {lang:<10} : {count:>5} baris")

    # ─────────────────────────────────────────
    # 8. Pisahkan baris high-confidence → id / en / other
    # ─────────────────────────────────────────
    df_id    = df_high[df_high["lang"] == "id"].copy()
    df_id["text_id"] = df_id["text_merge"]   # ← tambahan: salin teks ke kolom text_id
    df_en    = df_high[df_high["lang"] == "en"].copy()
    df_other = df_high[~df_high["lang"].isin(["id", "en"])].copy()

    save_data(df_id,    OUT_INDONESIAN, "[ID] ")
    save_data(df_en,    OUT_ENGLISH,    "[EN] ")
    save_data(df_other, OUT_OTHER,      "[Other] ")

    # 9. Ringkasan alur selanjutnya
    print(f"""
{'='*60}
✅ STEP 01 SELESAI

Alur selanjutnya:
  📌 {len(df_id)} baris bahasa Indonesia → DIPERTAHANKAN
       File: {OUT_INDONESIAN}

  🔄 {len(df_en)} baris bahasa Inggris → MASUK 02_translation.py
       File: {OUT_ENGLISH}

  ⚠️  {len(df_other)} baris bahasa lain → cek manual jika perlu
       File: {OUT_OTHER}

  🔎 {len(df_manual)} baris confidence < {CONFIDENCE_THRESHOLD} → WAJIB cek manual
       File: {OUT_MANUAL}
       (Baris ini TIDAK ikut masuk ke file id/en/other)

Jalankan: python 02_translation.py
{'='*60}
""")


if __name__ == "__main__":
    main()
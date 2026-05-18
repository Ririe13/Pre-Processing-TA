"""
=============================================================
STEP 6 - STOPWORD REMOVAL
=============================================================
Input  : output/05_tokenizing.csv
Output : output/06_stopword_removal.csv

Yang dilakukan:
  - Menghapus stopwords dari list token
  - Menggunakan stopwords NLTK Bahasa Indonesia
  - Ditambah custom stopwords slang/informal Indonesia
=============================================================

Install dependency:
    pip install nltk
    python -c "import nltk; nltk.download('stopwords')"
"""

import ast
import pandas as pd
import nltk
from nltk.corpus import stopwords

# ============================================================
# KONFIGURASI
# ============================================================
INPUT_FILE   = "output/05_tokenizing.csv"
OUTPUT_FILE  = "output/06_stopword_removal.csv"
TOKEN_COLUMN = "tokens_str"         # Kolom list token dari step 3
# ============================================================

nltk.download("stopwords", quiet=True)

# Stopwords NLTK Kamus Bahasa Indonesia
NLTK_STOPWORDS = set(stopwords.words("indonesian"))

# Custom stopwords: slang, singkatan, filler words
CUSTOM_STOPWORDS = {
    "yg", "dgn", "utk", "tdk", "gak", "ga", "gk", "udah", "udh",
    "aja", "nih", "sih", "deh", "dong", "loh", "lah", "kah", "ya",
    "yaa", "wkwk", "haha", "hihi", "hehe", "hm", "eh", "ah", "oh",
    "oke", "ok", "iya", "nggak", "ngga", "enggak", "juga", "pun",
    "biar", "supaya", "agar", "karena", "karna", "krn", "soalnya",
    "emang", "memang", "mau", "kalo", "kalau",
    "gimana", "bgmn", "gmn", "gitu", "kayak", "kayaknya", "kaya",
    "banget", "bgt", "banyak", "sdh", "sudah", "blm", "belum",
    "bisa", "bs", "saja", "hanya", "tp", "tapi",
    "dan", "atau", "dengan", "di", "ke", "dari", "pada", "untuk",
    "yang", "ini", "itu", "ada", "tidak", "bukan", "lebih", "sangat",
}

ALL_STOPWORDS = NLTK_STOPWORDS.union(CUSTOM_STOPWORDS)


def remove_stopwords(tokens) -> list:
    # Parse string representasi list jika perlu
    if isinstance(tokens, str):
        try:
            tokens = ast.literal_eval(tokens)
        except Exception:
            tokens = tokens.split()
    if not isinstance(tokens, list):
        return []
    return [word for word in tokens if word not in ALL_STOPWORDS]


def main():
    print(f"[STEP 6 - STOPWORD REMOVAL]")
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
    print(f"Total stopwords aktif : {len(ALL_STOPWORDS)} kata")
    print(f"Total data            : {total} baris\n")

    df["after_stopword"] = df[TOKEN_COLUMN].apply(remove_stopwords)
    df["after_stopword_str"] = df["after_stopword"].apply(lambda x: str(x))

    # Statistik pengurangan token
    df["token_before"] = df[TOKEN_COLUMN].apply(
        lambda x: len(ast.literal_eval(x)) if isinstance(x, str) else 0
    )
    df["token_after"] = df["after_stopword"].apply(len)
    df["token_removed"] = df["token_before"] - df["token_after"]

    df.to_csv(OUTPUT_FILE, index=False, encoding="utf-8")

    avg_before  = df["token_before"].mean()
    avg_after   = df["token_after"].mean()
    avg_removed = df["token_removed"].mean()

    print(f"[PREVIEW] 3 contoh hasil stopword removal:")
    for i, row in df[[TOKEN_COLUMN, "after_stopword"]].head(3).iterrows():
        before = ast.literal_eval(row[TOKEN_COLUMN]) if isinstance(row[TOKEN_COLUMN], str) else []
        after  = row["after_stopword"]
        print(f"  [{i+1}] Before : {before}")
        print(f"       After  : {after}")
        print(f"       Dihapus: {len(before) - len(after)} token")
        print()

    print(f"Rata-rata token sebelum : {avg_before:.1f}")
    print(f"Rata-rata token sesudah : {avg_after:.1f}")
    print(f"Rata-rata token dihapus : {avg_removed:.1f}")
    print(f"\n[SELESAI] Disimpan ke: {OUTPUT_FILE} ({total} baris)")


if __name__ == "__main__":
    main()
"""
============================================================
STEP 02: PENERJEMAHAN BAHASA INGGRIS → INDONESIA
============================================================
Input  : output/01_lang_english.csv   (HANYA baris bahasa Inggris
                                        hasil pisahan dari Step 01)
Output : output/02_after_translation.csv

Strategi pencegahan kata hancur:
  1. Title Case Normalization  → CAPS → Title Case sebelum masuk model
  2. Bracket Content Guard     → konten dalam () dicek; jika sudah ID,
                                  singkatan, atau < MIN_WORDS → dipertahankan
  3. Chunk Long Text           → teks panjang dipecah per kalimat/koma,
                                  diterjemahkan per chunk, lalu digabung.
                                  Tidak ada karakter yang terbuang.
  4. Translation Validation    → hasil dicek; jika aneh → pakai teks asli

Catatan:
  - File ini HANYA memproses baris bahasa Inggris dari Step 01.
  - Penggabungan dengan baris Indonesia dilakukan di 03_merge.py.
============================================================
"""

import os
import re
import torch
import pandas as pd
from transformers import MarianMTModel, MarianTokenizer, pipeline

# ─────────────────────────────────────────────
# KONFIGURASI
# ─────────────────────────────────────────────
INPUT_CSV              = "output/01_lang_english.csv"    # ← HANYA baris EN dari Step 01
OUTPUT_CSV             = "output/02_english_after_translation.csv"
MODEL_NAME             = "Helsinki-NLP/opus-mt-en-id"
MAX_CHARS              = 450
MIN_WORDS_TO_TRANSLATE = 1   # frasa dalam kurung: terjemahkan jika ≥ 1 kata


# ─────────────────────────────────────────────
# UTILITAS
# ─────────────────────────────────────────────

def is_indonesian_phrase(text: str) -> bool:
    """Deteksi kasar apakah frasa sudah Bahasa Indonesia."""
    ID_MARKERS = {
        "dan", "atau", "yang", "dengan", "untuk", "dari", "dalam",
        "pada", "adalah", "ini", "itu", "tidak", "akan", "dapat",
        "telah", "sudah", "oleh", "serta", "bagi", "agar", "karena",
        "ke", "di", "anda", "kita", "kami", "mereka", "sebagai",
        "memahami", "mengenai", "laporan", "keuangan", "tentang",
    }
    words = set(text.lower().split())
    return bool(words & ID_MARKERS)


def is_abbreviation_or_code(text: str) -> bool:
    """
    Cek apakah teks adalah singkatan / kode teknis murni.
    Hanya menangkap yang BENAR-BENAR singkatan, bukan kata biasa pendek.
    """
    ABBR_PATTERNS = [
        r"^[A-Z]{2,6}$",                 # ALL CAPS: NLP, AI, CNN
        r"^\d[\d\-\.]+$",                # kode angka / ISBN
        r"^[A-Z]{1,4}[\s\-]\d",         # kode+angka: vol 2, ed 3
        r"^(vol|ed|no|pp|fig|tab|eq|rev|dept|univ|dr|mr|mrs|prof)\b",
    ]
    t = text.strip()
    for pat in ABBR_PATTERNS:
        if re.match(pat, t, re.IGNORECASE):
            return True
    return False


def title_case_normalize(text: str) -> str:
    """Ubah ALL CAPS ke Title Case agar MarianMT bekerja lebih baik."""
    def fix_word(w: str) -> str:
        if len(w) > 2 and w.isupper():
            return w.capitalize()
        return w
    return " ".join(fix_word(w) for w in text.split())


def validate_translation(original: str, translated: str) -> str:
    """
    Validasi hasil terjemahan.
    - Teks sangat pendek (≤2 kata): hanya tolak jika ada karakter aneh.
    - Teks normal: tolak jika panjang hasil < 15% panjang asli atau ada karakter aneh.
    """
    if not translated or not translated.strip():
        return original

    word_count = len(original.split())
    if word_count <= 1:
        weird = sum(1 for c in translated if ord(c) > 1000)
        return original if weird > 1 else translated

    ratio = len(translated) / max(len(original), 1)
    if ratio < 0.15:
        return original

    weird = sum(1 for c in translated if ord(c) > 1000)
    if weird > 1:
        return original

    return translated


# ─────────────────────────────────────────────
# CHUNKING TEKS PANJANG
# ─────────────────────────────────────────────

def chunk_text(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """
    Pecah teks panjang menjadi chunk aman untuk model.
    Hierarki: per kalimat → per koma → per kata.
    Tidak ada karakter yang terbuang.
    """
    if len(text) <= max_chars:
        return [text]

    sentences   = re.split(r'(?<=[.!?:;])\s+', text.strip())
    chunks      : list[str] = []
    current     : list[str] = []
    current_len = 0

    for sent in sentences:
        if len(sent) > max_chars:
            if current:
                chunks.append(" ".join(current))
                current, current_len = [], 0

            sub_parts = re.split(r'(?<=,)\s+', sent)
            sub_chunk : list[str] = []
            sub_len   = 0

            for part in sub_parts:
                if len(part) > max_chars:
                    if sub_chunk:
                        chunks.append(" ".join(sub_chunk))
                        sub_chunk, sub_len = [], 0
                    words   = part.split()
                    w_chunk : list[str] = []
                    w_len   = 0
                    for w in words:
                        if w_len + len(w) + 1 > max_chars and w_chunk:
                            chunks.append(" ".join(w_chunk))
                            w_chunk, w_len = [], 0
                        w_chunk.append(w)
                        w_len += len(w) + 1
                    if w_chunk:
                        chunks.append(" ".join(w_chunk))

                elif sub_len + len(part) + 1 > max_chars and sub_chunk:
                    chunks.append(" ".join(sub_chunk))
                    sub_chunk, sub_len = [part], len(part)
                else:
                    sub_chunk.append(part)
                    sub_len += len(part) + 1

            if sub_chunk:
                chunks.append(" ".join(sub_chunk))

        elif current_len + len(sent) + 1 > max_chars and current:
            chunks.append(" ".join(current))
            current, current_len = [sent], len(sent)
        else:
            current.append(sent)
            current_len += len(sent) + 1

    if current:
        chunks.append(" ".join(current))

    return [c.strip() for c in chunks if c.strip()]


# ─────────────────────────────────────────────
# SEGMENTASI TEKS (pisahkan konten dalam kurung)
# ─────────────────────────────────────────────

def split_into_segments(text: str) -> list[dict]:
    """Pecah teks menjadi segmen: luar kurung dan dalam kurung."""
    segments = []
    pattern  = re.compile(r"(\([^)]*\)|\[[^\]]*\]|\{[^}]*\})")
    last_end = 0

    for match in pattern.finditer(text):
        start, end = match.start(), match.end()
        if start > last_end:
            segments.append({
                "content": text[last_end:start],
                "in_bracket": False, "open": "", "close": "",
            })
        raw   = match.group()
        inner = raw[1:-1].strip()
        segments.append({
            "content": inner,
            "in_bracket": True, "open": raw[0], "close": raw[-1],
        })
        last_end = end

    if last_end < len(text):
        segments.append({
            "content": text[last_end:],
            "in_bracket": False, "open": "", "close": "",
        })
    return segments


def should_translate_bracket_content(content: str) -> bool:
    """Tentukan apakah konten dalam kurung perlu diterjemahkan."""
    if len(content.split()) < MIN_WORDS_TO_TRANSLATE:
        return False
    if is_abbreviation_or_code(content):
        return False
    if is_indonesian_phrase(content):
        return False
    return True


# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────

print("=" * 60)
print("STEP 02 – PENERJEMAHAN BAHASA INGGRIS → INDONESIA")
print("=" * 60)
print(f"\n🔄 Memuat model: {MODEL_NAME} ...")
tokenizer  = MarianTokenizer.from_pretrained(MODEL_NAME)
model_mt   = MarianMTModel.from_pretrained(MODEL_NAME)
translator = pipeline(
    "translation",
    model=model_mt,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1,
    max_length=512,
    truncation=True,
)
print("✅ Model berhasil dimuat.")


# ─────────────────────────────────────────────
# FUNCTION TERJEMAHAN
# ─────────────────────────────────────────────

def translate_segment(text: str) -> str:
    """
    Terjemahkan satu segmen teks.
    Teks panjang → dipecah chunk → terjemahkan per chunk → gabung.
    """
    text = text.strip()
    if not text or len(text) < 1:
        return text

    normalized = title_case_normalize(text)

    if len(normalized) <= MAX_CHARS:
        try:
            result = translator(normalized)[0]["translation_text"]
            return validate_translation(text, result)
        except Exception as e:
            print(f"  ⚠️  Gagal menerjemahkan segmen: {str(e)[:80]}")
            return text

    # Teks panjang: chunk → terjemahkan per bagian → gabung
    chunks           = chunk_text(normalized, MAX_CHARS)
    translated_parts = []
    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
        try:
            part_result = translator(chunk)[0]["translation_text"]
            translated_parts.append(part_result)
        except Exception as e:
            print(f"  ⚠️  Gagal chunk {i+1}/{len(chunks)}: {str(e)[:60]}")
            translated_parts.append(chunk)

    combined = " ".join(translated_parts)
    return validate_translation(text, combined)


def smart_translate(text: str) -> str:
    """
    Pipeline terjemahan cerdas.
    - Teks tanpa kurung → langsung terjemahkan (dengan chunking jika panjang)
    - Teks berkurung    → segmen luar & dalam kurung diperlakukan terpisah
    """
    if not isinstance(text, str) or len(text.strip()) < 1:
        return text

    if not re.search(r"[(\[{]", text):
        return translate_segment(text)

    segments     = split_into_segments(text)
    result_parts = []

    for seg in segments:
        content = seg["content"]
        if not seg["in_bracket"]:
            result_parts.append(translate_segment(content))
        else:
            if should_translate_bracket_content(content):
                inner_translated = translate_segment(content)
                result_parts.append(
                    f"{seg['open']}{inner_translated}{seg['close']}"
                )
            else:
                result_parts.append(
                    f"{seg['open']}{content}{seg['close']}"
                )

    return " ".join(result_parts).strip()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)

def save_data(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


df_en = load_data(INPUT_CSV)
print(f"\n📂 Input  : {INPUT_CSV}")
print(f"📊 Total baris EN yang akan diterjemahkan: {len(df_en)}")
print("🔤 Memulai terjemahan...\n")

df_en["text_id"] = df_en["text_merge"].apply(smart_translate)

# Tampilkan 5 contoh
print("\n📋 Contoh 5 hasil terjemahan:")
print("-" * 80)
for i, (orig, trans) in enumerate(
    zip(df_en["text_merge"].head(5), df_en["text_id"].head(5))
):
    print(f"[{i+1}] ASLI  : {str(orig)[:110]}")
    print(f"     HASIL : {str(trans)[:110]}")
    print()

save_data(df_en, OUTPUT_CSV)
print(f"✅ Terjemahan selesai!")
print(f"   💾 Tersimpan → {OUTPUT_CSV}  ({len(df_en)} baris)")
print(f"\nSelanjutnya jalankan: python 03_merge.py")
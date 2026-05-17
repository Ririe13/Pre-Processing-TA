# utils.py
import re
import pandas as pd

def load_data(input_path="data/dataset.csv"):
    df = pd.read_csv(input_path)
    
    # Gabungkan Judul + Ringkasan agar lebih kaya informasi
    df['text'] = df['Judul_Buku'].fillna('') + ". " + df['Ringkasan'].fillna('')
    df['text'] = df['text'].str.strip()
    
    # Simpan kolom asli agar tetap ada di output
    return df

def save_data(df, output_path):
    df.to_csv(output_path, index=False, encoding='utf-8')
    print(f"✅ Data disimpan ke: {output_path} | Jumlah baris: {len(df)}")
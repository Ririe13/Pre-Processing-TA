import pandas as pd
import os

def main():
    print("============================================================")
    print("STEP 00 – MERGE KOLOM (Judul_Buku & Ringkasan)")
    print("============================================================")
    
    file_path = "data/dataset.csv"
    
    if not os.path.exists(file_path):
        print(f"❌ File tidak ditemukan: {file_path}")
        return
        
    print(f"📂 Membaca data: {file_path}")
    df = pd.read_csv(file_path)
    
    if "Judul_Buku" in df.columns and "Ringkasan" in df.columns:
        print("🔍 Menggabungkan kolom 'Judul_Buku' dan 'Ringkasan' menjadi field 'text_merge' ...")
        # Gabungkan dan atasi jika ada nilai kosong (NaN)
        df["text_merge"] = df["Judul_Buku"].fillna("") + ". " + df["Ringkasan"].fillna("")
        
        # Simpan hasilnya ke file dataset_merge.csv
        out_path = "data/dataset_merge.csv"
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"✅ Field berhasil digabungkan. File tersimpan: {out_path}")
    else:
        print("⚠️ Field 'Judul_Buku' atau 'Ringkasan' tidak ditemukan dalam dataset.")

if __name__ == "__main__":
    main()

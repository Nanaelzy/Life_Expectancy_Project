import pandas as pd
import os

# --- BAGIAN 1: CARI FILE DATA ---
# Kode ini otomatis mencari file di folder yang sama dengan script ini
path_induk = os.path.dirname(os.path.abspath(__file__))
lokasi_file = os.path.join(path_induk, '..', 'data', 'data.xlsx')
lokasi_file = os.path.normpath(lokasi_file)

print(f"Sedang mencari file di: {lokasi_file} ...")

# Coba baca file Excel
try:
    df = pd.read_excel(lokasi_file)
    print("✅ BERHASIL! File Excel ditemukan.")
except FileNotFoundError:
    print("❌ ERROR: File tidak ditemukan!")
    print("Pastikan nama file Anda 'data.xlsx'")
    exit()

# --- BAGIAN 2: BERSIH-BERSIH AWAL ---
print("\n--- Memulai Pembersihan ---")
print(f"Jumlah data awal: {df.shape[0]} baris.")

# 1. Bersihkan spasi di nama kolom (Biar tidak error saat dipanggil)
df.columns = [col.strip() for col in df.columns]

# 2. Hapus Negara Kecil (Sesuai Tugas)
negara_dibuang = [
    'Vanuatu', 'Tonga', 'Togo', 'Cabo Verde', 'Tuvalu', 'Niue', 
    'Monaco', 'Nauru', 'San Marino', 'Cook Islands', 
    'Federated States of Micronesia', 'Saint Kitts and Nevis', 
    'Marshall Islands', 'Palau', 'Dominica', 
    'Saint Vincent and the Grenadines', 'Kiribati', 'Holy See'
]
# Simbol '~' artinya "KECUALI negara yang ada di daftar"
df = df[~df['Country'].isin(negara_dibuang)].copy()
print(f"Sisa data setelah hapus negara kecil: {df.shape[0]} baris.")


# --- BAGIAN 3: ATURAN SUPERVISED LEARNING ---
# Karena kita mau memprediksi 'Life expectancy', kalau jawabannya kosong, 
# datanya tidak bisa dipakai belajar. Harus dihapus.

# Hapus baris jika kolom 'Life expectancy' kosong
df_bersih = df.dropna(subset=['Life expectancy']).copy()
print(f"Sisa data setelah hapus Target kosong: {df_bersih.shape[0]} baris.")


# --- BAGIAN 4: ISI DATA BOLONG (IMPUTASI) ---
# Kolom lain yang bolong (seperti GDP) kita isi dengan nilai tengah (Median)
# Kita isi berdasarkan kelompok 'Status' (Negara Maju/Berkembang) biar akurat.

daftar_kolom_diisi = ['Population', 'Hepatitis B', 'GDP', 'Total expenditure', 
                      'Alcohol', 'BMI', 'Schooling', 'Income composition of resources']

for kolom in daftar_kolom_diisi:
    if kolom in df_bersih.columns:
        # Isi yang kosong dengan Median kelompoknya
        df_bersih[kolom] = df_bersih.groupby('Status')[kolom].transform(lambda x: x.fillna(x.median()))

print("✅ Imputasi data kosong selesai.")


# --- BAGIAN 5: SIMPAN HASILNYA ---
nama_file_baru = 'data_siap_pakai.xlsx'
lokasi_simpan  = os.path.normpath(os.path.join(path_induk, '..', 'data', nama_file_baru))

# Simpan jadi Excel lagi
df_bersih.to_excel(lokasi_simpan, index=False)

print("\n" + "="*50)
print("🎉 SUKSES! Data cleaning selesai.")
print(f"File baru telah dibuat: {nama_file_baru}")
print("Silakan buka folder Anda dan cek file tersebut.")
print("="*50) 
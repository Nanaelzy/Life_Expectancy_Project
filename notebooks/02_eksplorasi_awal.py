import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re

# --- 1. SETTING JALUR FILE ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Berdasarkan struktur gambar: data di folder 'data'
DATA_PATH = os.path.join(BASE_DIR, '..', 'data')
RESULTS_PATH = os.path.join(BASE_DIR, '..', 'results')

if not os.path.exists(RESULTS_PATH):
    os.makedirs(RESULTS_PATH)

# Menggunakan file .xlsx sesuai struktur gambar
nama_file_bersih = 'data_siap_pakai.xlsx' 
lokasi_file_bersih = os.path.join(DATA_PATH, nama_file_bersih)

try:
    # Membaca file Excel
    df = pd.read_excel(lokasi_file_bersih)
    print("="*65)
    print("✅ DATA LOADED: Data siap pakai (.xlsx) berhasil dimuat.")
    print("="*65)
except FileNotFoundError:
    print(f"❌ ERROR: File {nama_file_bersih} TIDAK DITEMUKAN di {DATA_PATH}.")
    print("SOLUSI: Pastikan 01_bersih_data.py menyimpan file data_siap_pakai.xlsx di folder 'data'.")
    exit()

# Setting visualisasi dasar
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = [10, 6]

# --- Membersihkan Nama Kolom secara Menyeluruh ---
def clean_column_names(df):
    cols = df.columns
    new_cols = []
    for col in cols:
        cleaned_col = re.sub(r'[^A-Za-z0-9_]+', ' ', col).strip().replace(' ', '_')
        new_cols.append(cleaned_col)
    df.columns = new_cols
    return df

df = clean_column_names(df)
print(f"INFO: Nama kolom telah dibersihkan. Contoh kolom: {df.columns[3]}")
print("-"*65)


# ==========================================
# TAHAP 04: EKSPLORASI AWAL (PROFIL DATA)
# ==========================================

print("\n\n--- TAHAP 04: EKSPLORASI DATA AWAL ---")

# 1. Statistik Deskriptif Kunci (Tabel untuk Slide 04 PPT)
print("\n## 1. STATISTIK DESKRIPTIF FITUR KUNCI")
print("----------------------------------------------------------------------------------------------------------------------------------")

# Menggunakan to_string() dengan format yang lebih rapi untuk DataFrame
deskriptif = df[['Life_expectancy', 'GDP', 'Schooling', 'Adult_Mortality']].describe().T
# Menampilkan dengan to_string untuk kontrol formatting
# Mengatur format untuk menghilangkan notasi saintifik yang berlebihan pada GDP
print(deskriptif.to_string(float_format="{:,.2f}".format)) 
print("----------------------------------------------------------------------------------------------------------------------------------")


# 2. Sebaran Status Negara (Human View)
print("\n## 2. SEBARAN STATUS NEGARA (DEVELOPED vs DEVELOPING)")
print("-----------------------------------------------------")
status_counts = df['Status'].value_counts()
# Menggunakan to_string() untuk output Series yang lebih rapi
print(status_counts.to_string(header=True, name="Status Count"))
print("-----------------------------------------------------")


# Visualisasi 1: Bar Chart Status Negara (Untuk Slide 04 PPT)
plt.figure(figsize=(7, 5))
sns.countplot(x=df['Status'], palette='pastel', order=status_counts.index)
plt.title("Visual 1: Jumlah Data Negara Maju vs Berkembang (2000-2015)")
plt.xlabel("Status Negara")
plt.ylabel("Jumlah Baris Data (Tahun x Negara)")
plt.text(0.5, 0.9, f"Developing: {status_counts.get('Developing', 0)} baris", 
         transform=plt.gca().transAxes, ha='center', fontsize=10, bbox=dict(facecolor='white', alpha=0.7))
plt.text(0.5, 0.8, f"Developed: {status_counts.get('Developed', 0)} baris", 
         transform=plt.gca().transAxes, ha='center', fontsize=10, bbox=dict(facecolor='white', alpha=0.7))
plt.savefig(os.path.join(RESULTS_PATH, '02_sebaran_status.png'))
print("\n-> Visual 1 (02_sebaran_status.png) berhasil dibuat dan disimpan di /results/.")

# 3. Visualisasi Tambahan: Distribusi Harapan Hidup (Histogram)
plt.figure(figsize=(8, 5))
sns.histplot(df['Life_expectancy'], bins=20, kde=True, color='darkblue')
plt.title("Visual Tambahan: Distribusi Harapan Hidup")
plt.xlabel("Life Expectancy (Tahun)")
plt.ylabel("Frekuensi")
plt.savefig(os.path.join(RESULTS_PATH, '02b_distribusi_life_expectancy.png'))
# plt.show()
print("-> Visual Tambahan (02b_distribusi_life_expectancy.png) berhasil dibuat.")

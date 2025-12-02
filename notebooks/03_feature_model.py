import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- 1. SETTING JALUR FILE ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, '..', 'data') 
RESULTS_PATH = os.path.join(BASE_DIR, '..', 'results')

# Membaca data bersih dari folder 'data'
nama_file_bersih = 'data_siap_pakai.xlsx'
lokasi_file_bersih = os.path.join(DATA_PATH, nama_file_bersih)

try:
    df = pd.read_excel(lokasi_file_bersih)
    print("="*75)
    print(f"✅ DATA LOADED: {nama_file_bersih} berhasil dimuat.")
    print("="*75)
except FileNotFoundError:
    print(f"❌ ERROR: File {nama_file_bersih} TIDAK DITEMUKAN di {DATA_PATH}. Pastikan 01_cleaning.py berjalan.")
    exit()

# Membersihkan Nama Kolom (Diulang untuk keamanan)
def clean_column_names(df):
    cols = df.columns
    new_cols = []
    for col in cols:
        cleaned_col = re.sub(r'[^A-Za-z0-9_]+', ' ', col)
        cleaned_col = cleaned_col.strip().replace(' ', '_')
        new_cols.append(cleaned_col)
    df.columns = new_cols
    return df
df = clean_column_names(df)


# ==========================================
# TAHAP 05: FEATURE ENGINEERING
# ==========================================
print("\n" + "#"*75)
print("## TAHAP 05: FEATURE ENGINEERING (Transformasi dan Encoding)")
print("#"*75)

# 1. Hapus Kolom Tidak Perlu (Country dan Year)
df_engineered = df.drop(columns=['Country', 'Year'])
print("  [1/3] Hapus Kolom Tidak Perlu: 'Country' dan 'Year' dihapus.")

# 2. Log Transformation (Log GDP)
df_engineered['log_GDP'] = np.log1p(df_engineered['GDP'])
df_engineered = df_engineered.drop(columns=['GDP'])
print("  [2/3] Transformasi Numerik: Log Transformation untuk GDP (-> log_GDP) selesai.")

# 3. One-Hot Encoding (OHE) untuk Status
df_engineered = pd.get_dummies(df_engineered, columns=['Status'], drop_first=True)
print("  [3/3] Transformasi Kategorikal: One-Hot Encoding Status (Status_Developing) selesai.")
print("-" * 75)


# ==========================================
# TAHAP 04 (Lanjutan): EKSPLORASI KORELASI (Output Slide 04)
# ==========================================
print("\n" + "="*75)
print("## TAHAP 04 (Lanjutan): ANALISIS KORELASI & VISUALISASI")
print("="*75)

# Hitung matriks korelasi pada data yang sudah di-engineer
corr_matrix = df_engineered.corr(numeric_only=True)
life_corr = corr_matrix['Life_expectancy'].sort_values(ascending=False)

print("\n### TOP 6 FAKTOR KORELASI dengan Life Expectancy:")
print("-------------------------------------------------------------------")
# Menggunakan to_string() dengan format float yang lebih terkontrol
print(life_corr.head(6).to_string(float_format="{:.6f}".format, name="Korelasi"))
print("-------------------------------------------------------------------")

# Visualisasi 2: Heatmap Korelasi
# PERBAIKAN: Menggunakan ukuran figure yang lebih besar dan plt.tight_layout()
plt.figure(figsize=(14, 12)) 
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', linewidths=0.5)
plt.title("Visual 2: Heatmap Korelasi Antar Variabel")

# Mengatur rotasi label sumbu X dan Y untuk memastikan keterbacaan
plt.xticks(rotation=45, ha='right') # Rotasi 45 derajat agar tidak bertumpuk
plt.yticks(rotation=0) # Rotasi 0 derajat agar mudah dibaca

# Penyesuaian layout otomatis
plt.tight_layout() 

plt.savefig(os.path.join(RESULTS_PATH, '02_heatmap_korelasi.png'))
print("\n[Visualisasi]")
print("-> Visual 2 (02_heatmap_korelasi.png) berhasil dibuat (Label sudah diatasi).") 


# Visualisasi 3: Scatter Plot Faktor Terkuat
fitur_kuat_pos = life_corr.index[1]
fitur_kuat_neg = life_corr.index[-1]
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1) # Plot Positif
sns.scatterplot(x=df_engineered[fitur_kuat_pos], y=df_engineered['Life_expectancy'], alpha=0.6)
plt.title(f'Visual 3a: Hubungan {fitur_kuat_pos} (Positif Kuat)')

plt.subplot(1, 2, 2) # Plot Negatif
sns.scatterplot(x=df_engineered[fitur_kuat_neg], y=df_engineered['Life_expectancy'], alpha=0.6, color='red')
plt.title(f'Visual 3b: Hubungan {fitur_kuat_neg} (Negatif Kuat)')

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, '03_scatter_plots.png'))
print("-> Visual 3 (03_scatter_plots.png) berhasil dibuat.") 


# ==========================================
# TAHAP 05 (Lanjutan): SCALING DAN TRAIN-TEST SPLIT
# ==========================================
print("\n" + "#"*75)
print("## TAHAP 05 (LANJUTAN): SCALING DAN DATA SPLIT")
print("#"*75)

# Definisi X (Prediktor) dan Y (Target)
X = df_engineered.drop('Life_expectancy', axis=1)
Y = df_engineered['Life_expectancy']

# Scaling (Wajib untuk Regresi)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns)
print("  [1/2] Scaling: StandardScaler berhasil diterapkan pada fitur X.")

# Train-Test Split (Data Siap Model Training)
X_train, X_test, Y_train, Y_test = train_test_split(
    X_scaled_df, Y, 
    test_size=0.2, 
    random_state=42 
)
print("  [2/2] Data Split: Data dibagi menjadi Train (80%) dan Test (20%).")

print("\n" + "=" * 75)
print("=== Data Siap untuk TAHAP 06 (Predictive Modeling) ===")
print("=" * 75)
print(f"  - X Train (Pelatihan) Shape: {X_train.shape}")
print(f"  - X Test (Pengujian) Shape : {X_test.shape}")
print(f"  - Y Train (Target) Shape : {Y_train.shape}")
print(f"  - Y Test (Target) Shape : {Y_test.shape}")
print("-" * 75)
import pandas as pd
import numpy as np
import os
import joblib 
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

# --- 1. SETTING JALUR FILE DAN MUAT DATA SPLIT ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_PATH = os.path.join(BASE_DIR, '..', 'results')
MODEL_PATH = os.path.join(BASE_DIR, '..', 'models') 
DATA_SPLIT_PATH = os.path.join(BASE_DIR, '..', 'data_split') 

os.makedirs(MODEL_PATH, exist_ok=True) 

try:
    # Memuat data yang sudah di-split dan di-scaled
    X_train = joblib.load(os.path.join(DATA_SPLIT_PATH, 'X_train.pkl'))
    X_test = joblib.load(os.path.join(DATA_SPLIT_PATH, 'X_test.pkl'))
    Y_train = joblib.load(os.path.join(DATA_SPLIT_PATH, 'Y_train.pkl'))
    Y_test = joblib.load(os.path.join(DATA_SPLIT_PATH, 'Y_test.pkl'))
    
    print("="*80)
    print("✅ DATA LOADED: X_train, X_test, Y_train, Y_test berhasil dimuat dari file .pkl.")
    print("="*80)
    
except FileNotFoundError:
    print(f"❌ ERROR: File data split TIDAK DITEMUKAN di {DATA_SPLIT_PATH}.")
    print("   Pastikan 03_feature_model.py sudah dijalankan dan data split disimpan.")
    exit()


# --- 2. Fungsi Evaluasi Model ---
def evaluate_model(y_true, y_pred, model_name):
    """Menghitung dan mencetak metrik evaluasi model dengan format yang lebih bersih."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    
    print(" " + "="*45)
    print(f"📈 Hasil Evaluasi Model: {model_name}")
    print("=" * 45)
    print(f"  R-squared (R2) Score          : {r2:.4f}")
    print(f"  Mean Absolute Error (MAE)   : {mae:.4f} tahun")
    print(f"  Root Mean Squared Error (RMSE): {rmse:.4f} tahun")
    print("=" * 45)
    
    return {'R2': r2, 'MAE': mae, 'RMSE': rmse}


print("\n")
print("=== TAHAP 06: PREDICTIVE MODELING (Regresi) ===")
print(" ") 

# Inisialisasi variabel prediksi untuk model terbaik
Y_pred_best = None
best_model_name = ""
best_regressor = None

# --- 3. Model 1: Linear Regression (Baseline) ---
print("--- 3a. Melatih Linear Regression (Baseline) ---")
print(" ")
lin_reg = LinearRegression()
lin_reg.fit(X_train, Y_train)
Y_pred_lin_reg = lin_reg.predict(X_test)
eval_lin_reg = evaluate_model(Y_test, Y_pred_lin_reg, "Linear Regression")
joblib.dump(lin_reg, os.path.join(MODEL_PATH, 'linear_regression_model.pkl'))
print(f"\n-> Model Linear Regression disimpan di {MODEL_PATH}")
print(" ")


# --- 4. Model 2: Random Forest Regressor (Advanced) ---
print("--- 3b. Melatih Random Forest Regressor ---")

rf_reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1) 
rf_reg.fit(X_train, Y_train)
Y_pred_rf_reg = rf_reg.predict(X_test)
eval_rf_reg = evaluate_model(Y_test, Y_pred_rf_reg, "Random Forest Regressor")
joblib.dump(rf_reg, os.path.join(MODEL_PATH, 'random_forest_regressor_model.pkl'))
print(f"\n-> Model Random Forest Regressor disimpan di {MODEL_PATH}")
print(" ")


# --- 5. Perbandingan Hasil dan Penentuan Model Terbaik ---
results_df = pd.DataFrame({
    'Model': ['Linear Regression', 'Random Forest Regressor'],
    'R2_Score': [eval_lin_reg['R2'], eval_rf_reg['R2']],
    'MAE': [eval_lin_reg['MAE'], eval_rf_reg['MAE']],
    'RMSE': [eval_lin_reg['RMSE'], eval_rf_reg['RMSE']]
})

results_df = results_df.sort_values(by='R2_Score', ascending=False)
best_model_name = results_df.iloc[0]['Model']
best_r2 = results_df.iloc[0]['R2_Score']

if best_model_name == 'Random Forest Regressor':
    Y_pred_best = Y_pred_rf_reg
    best_regressor = rf_reg
else:
    Y_pred_best = Y_pred_lin_reg
    best_regressor = lin_reg

print("\n")
print("📊 PERBANDINGAN & KESIMPULAN")
print(" " + "="*55)
print("    RINGKASAN METRIK MODEL PADA DATA TEST")
print("="*55)
print(results_df.to_string(index=False, float_format="{:.4f}".format))
print("="*55)
print(f"\n🏆 Model {best_model_name} dipilih sebagai yang terbaik dengan R2 Score: **{best_r2:.4f}**.")


print("\n")
print(f"=== TAHAP 07: VISUALISASI HASIL MODEL ({best_model_name}) ===")
print(" ")

# --- Visualisasi 1: Aktual vs. Prediksi ---
plt.figure(figsize=(8, 6))
sns.scatterplot(x=Y_test, y=Y_pred_best, alpha=0.6)

# Tambahkan garis diagonal ideal (Aktual == Prediksi)
min_val = min(Y_test.min(), Y_pred_best.min())
max_val = max(Y_test.max(), Y_pred_best.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Garis Prediksi Ideal')

plt.title(f'Visual 4a: Aktual vs. Prediksi ({best_model_name})')
plt.xlabel('Harapan Hidup Aktual (Tahun)')
plt.ylabel('Harapan Hidup Prediksi (Tahun)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_PATH, '04a_actual_vs_predicted.png'))
print("\n[Visualisasi]")
print("-> Visual 4a (04a_actual_vs_predicted.png) berhasil dibuat.")

# --- Visualisasi 2: Feature Importance (Hanya untuk Random Forest) ---
if best_model_name == 'Random Forest Regressor':
    print("\n--- Visualisasi 4b: Feature Importance ---")
    
    # Ambil Feature Importance
    importances = best_regressor.feature_importances_
    feature_names = X_train.columns
    feature_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(10)
    
    plt.figure(figsize=(10, 7))
    sns.barplot(x=feature_importances.values, y=feature_importances.index, color='skyblue')
    plt.title('Visual 4b: Top 10 Feature Importance (Random Forest)')
    plt.xlabel('Tingkat Kepentingan (Score)')
    plt.ylabel('Fitur')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_PATH, '04b_feature_importance.png'))
    print("-> Visual 4b (04b_feature_importance.png) berhasil dibuat.")
else:
    print("\n[Visualisasi]")
    print("-> Visual 4b (Feature Importance) tidak dibuat karena Linear Regression tidak memiliki fitur_importances.")


print("\n" + "-" * 120)
print(f"🎉 SEMUA PROSES MODELING & VISUALISASI SELESAI.")
print(f"   Visualisasi hasil disimpan di folder {RESULTS_PATH}")
print("-" * 120)
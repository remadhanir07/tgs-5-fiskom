import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==========================================================
# KONFIGURASI HALAMAN
# ==========================================================
st.set_page_config(page_title="Dashboard Analisis Tes Lengkap", layout="wide")
st.title("📊 Dashboard Analisis Hasil Tes 50 Siswa - 20 Soal")
st.markdown("Analisis Butir Soal dan Kemampuan Siswa (Classical Test Theory)")

# ==========================================================
# LOAD DATA
# ==========================================================
df = pd.read_excel("data_simulasi_50_siswa_20_soal.xlsx")
data = df.apply(pd.to_numeric, errors="coerce")

df["Total_Skor"] = data.sum(axis=1)

st.divider()

# ==========================================================
# 1️⃣ TABEL DATA RESPON SISWA (SEMUA SOAL)
# ==========================================================
st.header("1️⃣ Tabel Respons Siswa (Semua Soal)")

st.dataframe(data)

st.write(f"Jumlah Siswa: {data.shape[0]}")
st.write(f"Jumlah Soal: {data.shape[1]}")

st.divider()

# ==========================================================
# 2️⃣ STATISTIK SKOR SISWA
# ==========================================================
st.header("2️⃣ Statistik Skor Total")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Rata-rata", f"{df['Total_Skor'].mean():.2f}")
col2.metric("Standar Deviasi", f"{df['Total_Skor'].std():.2f}")
col3.metric("Skor Maksimum", int(df['Total_Skor'].max()))
col4.metric("Skor Minimum", int(df['Total_Skor'].min()))

fig1, ax1 = plt.subplots(figsize=(8,5))
ax1.hist(df["Total_Skor"], bins=10, edgecolor="black")
ax1.set_title("Distribusi Skor Total")
ax1.set_xlabel("Total Skor")
ax1.set_ylabel("Frekuensi")
ax1.grid(alpha=0.3)
st.pyplot(fig1)

st.divider()

# ==========================================================
# 3️⃣ TINGKAT KESUKARAN
# ==========================================================
st.header("3️⃣ Analisis Tingkat Kesukaran")

p_value = data.mean()

tabel_kesukaran = pd.DataFrame({
    "Soal": p_value.index,
    "Indeks Kesukaran (p)": p_value.values
})

st.dataframe(tabel_kesukaran)

fig2, ax2 = plt.subplots(figsize=(12,5))
bars = ax2.bar(p_value.index, p_value.values)
ax2.set_ylim(0,1)
ax2.set_title("Indeks Kesukaran Tiap Soal")
ax2.set_ylabel("Proporsi Benar")
ax2.set_xticklabels(p_value.index, rotation=45)

for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2, height + 0.02,
             f"{height:.2f}", ha='center', fontsize=8)

ax2.grid(axis='y', alpha=0.3)
st.pyplot(fig2)

st.divider()

# ==========================================================
# 4️⃣ DAYA PEMBEDA
# ==========================================================
st.header("4️⃣ Analisis Daya Pembeda (27%)")

sorted_df = df.sort_values("Total_Skor", ascending=False)
n = int(0.27 * len(df))

upper = sorted_df.head(n)
lower = sorted_df.tail(n)

D = upper.iloc[:, :20].mean() - lower.iloc[:, :20].mean()

tabel_daya = pd.DataFrame({
    "Soal": D.index,
    "Daya Pembeda (D)": D.values
})

st.dataframe(tabel_daya)

fig3, ax3 = plt.subplots(figsize=(12,5))
bars3 = ax3.bar(D.index, D.values)
ax3.set_title("Indeks Daya Pembeda Tiap Soal")
ax3.set_ylabel("Daya Pembeda")
ax3.axhline(0.30, linestyle="--")
ax3.axhline(0.20, linestyle="--")
ax3.set_xticklabels(D.index, rotation=45)

for bar in bars3:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, height + 0.02,
             f"{height:.2f}", ha='center', fontsize=8)

ax3.grid(axis='y', alpha=0.3)
st.pyplot(fig3)

st.divider()

# ==========================================================
# 5️⃣ RELIABILITAS KR-20
# ==========================================================
st.header("5️⃣ Reliabilitas Tes (KR-20)")

k = data.shape[1]
var_total = df["Total_Skor"].var()
p = data.mean()
q = 1 - p

kr20 = (k / (k - 1)) * (1 - (np.sum(p*q) / var_total))

st.metric("Koefisien KR-20", f"{kr20:.3f}")

st.divider()

# ==========================================================
# 6️⃣ KORELASI ANTAR SOAL
# ==========================================================
st.header("6️⃣ Tabel Korelasi Antar Soal")

corr = data.corr()
st.dataframe(corr)

fig5, ax5 = plt.subplots(figsize=(8,7))
im = ax5.imshow(corr, vmin=-1, vmax=1)
plt.colorbar(im)
ax5.set_xticks(range(len(corr.columns)))
ax5.set_yticks(range(len(corr.columns)))
ax5.set_xticklabels(corr.columns, rotation=90)
ax5.set_yticklabels(corr.columns)
ax5.set_title("Heatmap Korelasi Pearson")
st.pyplot(fig5)

st.divider()

# ==========================================================
# 7️⃣ SEGMENTASI SISWA
# ==========================================================
st.header("7️⃣ Segmentasi Kemampuan Siswa")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(data)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster = kmeans.fit_predict(X_scaled)

df["Cluster"] = cluster

cluster_mean = df.groupby("Cluster")["Total_Skor"].mean().sort_values(ascending=False)

st.subheader("Rata-rata Skor per Cluster")
st.dataframe(cluster_mean)

fig6, ax6 = plt.subplots(figsize=(6,4))
bars6 = ax6.bar(cluster_mean.index.astype(str), cluster_mean.values)
ax6.set_title("Rata-rata Skor per Cluster")
ax6.set_xlabel("Cluster")
ax6.set_ylabel("Rata-rata Skor")

for bar in bars6:
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2, height + 0.5,
             f"{height:.2f}", ha='center')

st.pyplot(fig6)

st.success("Dashboard Analisis Lengkap Siap Digunakan 🎓")
import sqlite3
import time
import numpy as np
import cupy as cp
import matplotlib.pyplot as plt

SHARDS = [
    ("db_shard_0.db", "Region_Barat"),
    ("db_shard_1.db", "Region_Tengah"),
    ("db_shard_2.db", "Region_Timur"),
]

print("=" * 60)
print("1. MENARIK DATA DARI 3 SHARD DATABASE (REPLIKASI + FRAGMENTASI)")
print("=" * 60)

t_load_start = time.perf_counter()
all_prices = []
all_qtys = []
all_discounts = []

for db_name, region in SHARDS:
    conn = sqlite3.connect(db_name)
    cur = conn.cursor()
    # JOIN tabel fragmentasi (transactions) dengan tabel replikasi (products)
    cur.execute("""
        SELECT p.unit_price, t.qty, t.discount_rate
        FROM transactions t
        JOIN products p ON t.product_id = p.product_id
    """)
    rows = cur.fetchall()
    conn.close()

    arr = np.array(rows, dtype=np.float64)
    all_prices.append(arr[:, 0])
    all_qtys.append(arr[:, 1])
    all_discounts.append(arr[:, 2])
    print(f"   Loaded {db_name} ({region}): {len(rows):,} baris")

prices_cpu = np.concatenate(all_prices)
qtys_cpu = np.concatenate(all_qtys)
discounts_cpu = np.concatenate(all_discounts)
t_load_end = time.perf_counter()
print(f"Total data tergabung: {len(prices_cpu):,} baris | Waktu load DB: {t_load_end - t_load_start:.3f} detik\n")

# Kita ulang komputasi berat 20x agar perbedaan kecepatan CPU vs GPU terlihat sangat jelas
ITERATIONS = 20

# ==========================================================
# 2. KOMPUTASI DI CPU (NumPy)
# ==========================================================
print("=" * 60)
print(f"2. KOMPUTASI DATA SCIENCE DI CPU (NumPy) - {ITERATIONS}x Iterasi")
print("=" * 60)

t_cpu_start = time.perf_counter()
for _ in range(ITERATIONS):
    gross = prices_cpu * qtys_cpu
    after_discount = gross * (1.0 - discounts_cpu)
    net_revenue = after_discount * 1.11  # PPN 11%
    # Skor analitik pelanggan (fungsi non-linear untuk simulasi beban Data Science)
    promo_score = np.log1p(net_revenue) * np.sqrt(qtys_cpu) + np.sin(discounts_cpu * np.pi)
    total_rev_cpu = float(np.sum(net_revenue))
    avg_score_cpu = float(np.mean(promo_score))
t_cpu_end = time.perf_counter()
cpu_time = t_cpu_end - t_cpu_start

print(f"   Total Pendapatan Bersih : Rp {total_rev_cpu:,.0f}")
print(f"   Rata-rata Skor Promo    : {avg_score_cpu:.4f}")
print(f"   Waktu Eksekusi CPU      : {cpu_time:.4f} detik\n")

# ==========================================================
# 3. KOMPUTASI PARALEL DI GPU (CUDA / CuPy RTX 3050)
# ==========================================================
print("=" * 60)
print(f"3. KOMPUTASI PARALEL DI GPU (CUDA / CuPy) - {ITERATIONS}x Iterasi")
print("=" * 60)

# Pindahkan data dari RAM (CPU) ke VRAM (GPU RTX 3050)
prices_gpu = cp.asarray(prices_cpu)
qtys_gpu = cp.asarray(qtys_cpu)
discounts_gpu = cp.asarray(discounts_cpu)

# Warm-up kernel GPU (agar kompilasi awal CUDA tidak dihitung ke waktu benchmark)
_ = cp.sum(prices_gpu * qtys_gpu)
cp.cuda.Stream.null.synchronize()

t_gpu_start = time.perf_counter()
for _ in range(ITERATIONS):
    gross_g = prices_gpu * qtys_gpu
    after_discount_g = gross_g * (1.0 - discounts_gpu)
    net_revenue_g = after_discount_g * 1.11
    promo_score_g = cp.log1p(net_revenue_g) * cp.sqrt(qtys_gpu) + cp.sin(discounts_gpu * cp.pi)
    total_rev_gpu = float(cp.sum(net_revenue_g))
    avg_score_gpu = float(cp.mean(promo_score_g))
cp.cuda.Stream.null.synchronize()
t_gpu_end = time.perf_counter()
gpu_time = t_gpu_end - t_gpu_start

print(f"   Total Pendapatan Bersih : Rp {total_rev_gpu:,.0f}")
print(f"   Rata-rata Skor Promo    : {avg_score_gpu:.4f}")
print(f"   Waktu Eksekusi GPU CUDA : {gpu_time:.4f} detik\n")

# ==========================================================
# 4. RINGKASAN & BUAT GRAFIK PERBANDINGAN
# ==========================================================
speedup = cpu_time / gpu_time
print("=" * 60)
print(f"HASIL AKHIR: GPU CUDA {speedup:.2f}x LEBIH CEPAT DARI CPU!")
print("=" * 60)

# Simpan grafik ke benchmark_cpu_vs_cuda.png
labels = ["CPU (NumPy)", "GPU CUDA (CuPy\nRTX 3050)"]
times = [cpu_time, gpu_time]
colors = ["#64748B", "#10B981"]

plt.figure(figsize=(7, 4.5))
bars = plt.bar(labels, times, color=colors, width=0.55)
plt.ylabel("Waktu Eksekusi (Detik) — Lebih Kecil Lebih Baik")
plt.title(f"Perbandingan Kecepatan CPU vs CUDA GPU\n(1,5 Juta Transaksi E-Commerce | {ITERATIONS}x Iterasi)")
plt.grid(axis="y", linestyle="--", alpha=0.5)

for bar, t in zip(bars, times):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + (max(times) * 0.03),
             f"{t:.4f} dtk", ha="center", va="bottom", fontweight="bold")

plt.ylim(0, max(times) * 1.22)
plt.tight_layout()
plt.savefig("benchmark_cpu_vs_cuda.png", dpi=150)
print("Grafik perbandingan disimpan ke: benchmark_cpu_vs_cuda.png")
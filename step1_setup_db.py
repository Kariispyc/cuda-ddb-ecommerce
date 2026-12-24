import sqlite3
import numpy as np
import time

# 1. Data Master Produk (Akan di-REPLIKASI ke semua 3 shard)
PRODUCTS = [
    (1, "Laptop Gaming RTX", "Elektronik", 12500000.0),
    (2, "Mouse Wireless", "Aksesoris", 250000.0),
    (3, "Keyboard Mechanical", "Aksesoris", 750000.0),
    (4, "Monitor 24 Inch", "Elektronik", 1850000.0),
    (5, "Headset Bluetooth", "Audio", 450000.0),
    (6, "SSD NVMe 1TB", "Komponen", 950000.0),
    (7, "RAM DDR4 16GB", "Komponen", 650000.0),
    (8, "Webcam HD 1080p", "Aksesoris", 350000.0),
    (9, "Meja Kerja Minimalis", "Furniture", 1200000.0),
    (10, "Kursi Ergonomis", "Furniture", 1500000.0),
]

ROWS_PER_SHARD = 500_000  # 500 ribu baris x 3 shard = 1.5 Juta transaksi
SHARDS = [
    ("db_shard_0.db", "Region_Barat"),
    ("db_shard_1.db", "Region_Tengah"),
    ("db_shard_2.db", "Region_Timur"),
]

start_all = time.time()
rng = np.random.default_rng(42)

for shard_id, (db_name, region) in enumerate(SHARDS):
    t0 = time.time()
    conn = sqlite3.connect(db_name)
    cur = conn.cursor()

    # Reset tabel jika sudah ada
    cur.execute("DROP TABLE IF EXISTS products")
    cur.execute("DROP TABLE IF EXISTS transactions")

    # Buat tabel products (REPLIKASI)
    cur.execute("""
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            product_name TEXT,
            category TEXT,
            unit_price REAL
        )
    """)
    cur.executemany("INSERT INTO products VALUES (?, ?, ?, ?)", PRODUCTS)

    # Buat tabel transactions (FRAGMENTASI HORIZONTAL)
    cur.execute("""
        CREATE TABLE transactions (
            tx_id INTEGER PRIMARY KEY,
            shard_id INTEGER,
            region TEXT,
            product_id INTEGER,
            qty INTEGER,
            discount_rate REAL,
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        )
    """)

    # Generate 500.000 data transaksi secara cepat dengan NumPy
    tx_ids = np.arange(shard_id * ROWS_PER_SHARD + 1, (shard_id + 1) * ROWS_PER_SHARD + 1)
    product_ids = rng.integers(1, 11, size=ROWS_PER_SHARD)
    qtys = rng.integers(1, 6, size=ROWS_PER_SHARD)
    discounts = rng.uniform(0.0, 0.25, size=ROWS_PER_SHARD).round(3)

    data = zip(
        tx_ids.tolist(),
        [shard_id] * ROWS_PER_SHARD,
        [region] * ROWS_PER_SHARD,
        product_ids.tolist(),
        qtys.tolist(),
        discounts.tolist(),
    )

    cur.executemany("INSERT INTO transactions VALUES (?, ?, ?, ?, ?, ?)", data)
    conn.commit()

    # Verifikasi jumlah baris
    cur.execute("SELECT COUNT(*) FROM products")
    p_count = cur.fetchone()[0]
    cur.execute("SELECT COUNT(*) FROM transactions")
    t_count = cur.fetchone()[0]
    conn.close()

    print(f"[{db_name} | {region}] Replikasi products: {p_count} baris | Fragmentasi transactions: {t_count:,} baris | Waktu: {time.time() - t0:.2f} detik")

print(f"\nSELESAI! Total 3 Shard siap ({ROWS_PER_SHARD * 3:,} transaksi) dalam {time.time() - start_all:.2f} detik.")
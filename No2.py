"""
Metode Iterasi Titik Tetap - GAUSS-SEIDEL
Sistem Persamaan Non-Linear
f1(x, y) = x² + xy - 10 = 0
f2(x, y) = y + 3xy² - 57 = 0

NIMx = 2: Menggunakan g2A dan g1B
g2A: y = √((10 - x²)/x) dari f1
g1B: x = √(10 - xy) dari f1
"""

import math

def f1(x, y):
    """Fungsi persamaan pertama"""
    return x**2 + x*y - 10

def f2(x, y):
    """Fungsi persamaan kedua"""
    return y + 3*x*y**2 - 57

def g2A(x, y):
    """Fungsi iterasi g2A: y = sqrt((10 - x²)/x)"""
    if x == 0:
        return y
    val = (10 - x**2) / x
    if val < 0:
        return y
    return math.sqrt(val)

def g1B(x, y):
    """Fungsi iterasi g1B: x = sqrt(10 - xy)"""
    val = 10 - x*y
    if val < 0:
        return x
    return math.sqrt(val)

def gauss_seidel_method(x0, y0, epsilon, max_iter=1000):
    """
    Metode Iterasi Titik Tetap - Gauss-Seidel
    
    Parameter:
    - x0, y0: tebakan awal
    - epsilon: toleransi galat
    - max_iter: maksimum iterasi
    
    Return:
    - x, y: solusi
    - iterasi: jumlah iterasi
    - data: data setiap iterasi
    """
    print("="*80)
    print("METODE ITERASI TITIK TETAP - GAUSS-SEIDEL")
    print("Fungsi Iterasi: g2A dan g1B (NIMx = 2)")
    print("="*80)
    print(f"Tebakan awal: x0 = {x0}, y0 = {y0}")
    print(f"Toleransi: {epsilon}")
    print("="*80)
    print()
    print(f"{'Iter':>5} {'x':>15} {'y':>15} {'f1(x,y)':>15} {'f2(x,y)':>15} {'Error':>15}")
    print("-"*80)
    
    x, y = x0, y0
    data = []
    
    for i in range(max_iter):
        # Hitung nilai fungsi
        f1_val = f1(x, y)
        f2_val = f2(x, y)
        
        # GAUSS-SEIDEL: Gunakan nilai baru segera setelah dihitung
        # Hitung x_new menggunakan nilai lama
        x_new = g1B(x, y)
        # Hitung y_new menggunakan x_new yang baru saja dihitung
        y_new = g2A(x_new, y)
        
        # Hitung error
        error = max(abs(x_new - x), abs(y_new - y))
        
        # Simpan data iterasi
        data.append({
            'iterasi': i,
            'x': x,
            'y': y,
            'x_new': x_new,
            'y_new': y_new,
            'f1': f1_val,
            'f2': f2_val,
            'error': error
        })
        
        # Cetak iterasi (10 iterasi pertama dan terakhir)
        if i < 10 or error < epsilon:
            print(f"{i:5d} {x:15.8f} {y:15.8f} {f1_val:15.8e} {f2_val:15.8e} {error:15.8e}")
        elif i == 10:
            print(f"{'...':>5} {'...':>15} {'...':>15} {'...':>15} {'...':>15} {'...':>15}")
        
        # Cek konvergensi
        if error < epsilon:
            print("-"*80)
            print(f"\n✓ KONVERGEN pada iterasi ke-{i}")
            print(f"\nSolusi:")
            print(f"  x = {x_new:.10f}")
            print(f"  y = {y_new:.10f}")
            print(f"\nVerifikasi:")
            print(f"  f1(x,y) = {f1(x_new, y_new):.10e}")
            print(f"  f2(x,y) = {f2(x_new, y_new):.10e}")
            print(f"\nJumlah iterasi: {i}")
            print("="*80)
            
            return x_new, y_new, i, data
        
        # Update nilai untuk iterasi berikutnya
        x, y = x_new, y_new
    
    # Tidak konvergen
    print("-"*80)
    print(f"\n✗ TIDAK KONVERGEN dalam {max_iter} iterasi")
    print(f"\nNilai terakhir:")
    print(f"  x = {x:.10f}")
    print(f"  y = {y:.10f}")
    print(f"  Error = {error:.10e}")
    print("="*80)
    
    return x, y, max_iter, data

def save_to_csv(data, filename="gauss_seidel_results.csv"):
    """Simpan hasil iterasi ke file CSV"""
    import csv
    
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Iterasi', 'x', 'y', 'x_new', 'y_new', 'f1(x,y)', 'f2(x,y)', 'Error'])
        
        for row in data:
            writer.writerow([
                row['iterasi'],
                f"{row['x']:.10f}",
                f"{row['y']:.10f}",
                f"{row['x_new']:.10f}",
                f"{row['y_new']:.10f}",
                f"{row['f1']:.10e}",
                f"{row['f2']:.10e}",
                f"{row['error']:.10e}"
            ])
    
    print(f"\n✓ Data berhasil disimpan ke {filename}")

# PROGRAM UTAMA
if __name__ == "__main__":
    # Parameter
    x0 = 1.5
    y0 = 3.5
    epsilon = 0.000001
    
    # Jalankan metode Gauss-Seidel
    x_sol, y_sol, iterations, data = gauss_seidel_method(x0, y0, epsilon)
    
    
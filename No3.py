"""
Metode NEWTON-RAPHSON
Sistem Persamaan Non-Linear
f1(x, y) = x² + xy - 10 = 0
f2(x, y) = y + 3xy² - 57 = 0
"""

import numpy as np

def f1(x, y):
    """Fungsi persamaan pertama"""
    return x**2 + x*y - 10

def f2(x, y):
    """Fungsi persamaan kedua"""
    return y + 3*x*y**2 - 57

def df1_dx(x, y):
    """Turunan parsial f1 terhadap x"""
    return 2*x + y

def df1_dy(x, y):
    """Turunan parsial f1 terhadap y"""
    return x

def df2_dx(x, y):
    """Turunan parsial f2 terhadap x"""
    return 3*y**2

def df2_dy(x, y):
    """Turunan parsial f2 terhadap y"""
    return 1 + 6*x*y

def jacobian_matrix(x, y):
    """
    Matriks Jacobian J(x,y)
    J = | ∂f1/∂x  ∂f1/∂y |
        | ∂f2/∂x  ∂f2/∂y |
    """
    return np.array([
        [df1_dx(x, y), df1_dy(x, y)],
        [df2_dx(x, y), df2_dy(x, y)]
    ])

def newton_raphson_method(x0, y0, epsilon, max_iter=1000):
    """
    Metode Newton-Raphson
    
    Formula: X_{n+1} = X_n - J^(-1) * F(X_n)
    
    Parameter:
    - x0, y0: tebakan awal
    - epsilon: toleransi galat
    - max_iter: maksimum iterasi
    
    Return:
    - x, y: solusi
    - iterasi: jumlah iterasi
    - data: data setiap iterasi
    """
    print("="*90)
    print("METODE NEWTON-RAPHSON")
    print("="*90)
    print(f"Tebakan awal: x0 = {x0}, y0 = {y0}")
    print(f"Toleransi: {epsilon}")
    print("="*90)
    print()
    print(f"{'Iter':>5} {'x':>15} {'y':>15} {'f1(x,y)':>15} {'f2(x,y)':>15} {'||F||':>15} {'Error':>15}")
    print("-"*90)
    
    x, y = x0, y0
    data = []
    
    for i in range(max_iter):
        # Hitung nilai fungsi
        f1_val = f1(x, y)
        f2_val = f2(x, y)
        F = np.array([f1_val, f2_val])
        
        # Hitung norm dari F
        norm_F = np.linalg.norm(F)
        
        # Hitung matriks Jacobian
        J = jacobian_matrix(x, y)
        
        # Cek determinan Jacobian
        det_J = np.linalg.det(J)
        
        # Selesaikan sistem linear: J * delta = -F
        # delta = X_{n+1} - X_n
        try:
            delta = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            print(f"\n✗ ERROR: Matriks Jacobian singular pada iterasi {i}")
            print(f"   Determinan J = {det_J:.10e}")
            return x, y, i, data
        
        # Update nilai
        x_new = x + delta[0]
        y_new = y + delta[1]
        
        # Hitung error (norm dari delta)
        error = np.linalg.norm(delta)
        
        # Simpan data iterasi
        data.append({
            'iterasi': i,
            'x': x,
            'y': y,
            'x_new': x_new,
            'y_new': y_new,
            'f1': f1_val,
            'f2': f2_val,
            'norm_F': norm_F,
            'det_J': det_J,
            'delta_x': delta[0],
            'delta_y': delta[1],
            'error': error
        })
        
        # Cetak iterasi
        print(f"{i:5d} {x:15.8f} {y:15.8f} {f1_val:15.8e} {f2_val:15.8e} {norm_F:15.8e} {error:15.8e}")
        
        # Cek konvergensi
        if error < epsilon:
            print("-"*90)
            print(f"\n✓ KONVERGEN pada iterasi ke-{i}")
            print(f"\nSolusi:")
            print(f"  x = {x_new:.10f}")
            print(f"  y = {y_new:.10f}")
            print(f"\nVerifikasi:")
            print(f"  f1(x,y) = {f1(x_new, y_new):.10e}")
            print(f"  f2(x,y) = {f2(x_new, y_new):.10e}")
            print(f"  ||F||   = {np.linalg.norm([f1(x_new, y_new), f2(x_new, y_new)]):.10e}")
            print(f"\nJumlah iterasi: {i}")
            print(f"Error terakhir: {error:.10e}")
            print("="*90)
            
            return x_new, y_new, i, data
        
        # Update nilai untuk iterasi berikutnya
        x, y = x_new, y_new
    
    # Tidak konvergen
    print("-"*90)
    print(f"\n✗ TIDAK KONVERGEN dalam {max_iter} iterasi")
    print(f"\nNilai terakhir:")
    print(f"  x = {x:.10f}")
    print(f"  y = {y:.10f}")
    print(f"  Error = {error:.10e}")
    print("="*90)
    
    return x, y, max_iter, data

def save_to_csv(data, filename="newton_raphson_results.csv"):
    """Simpan hasil iterasi ke file CSV"""
    import csv
    
    with open(filename, 'w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['Iterasi', 'x', 'y', 'x_new', 'y_new', 'f1(x,y)', 'f2(x,y)', 
                        '||F||', 'det(J)', 'delta_x', 'delta_y', 'Error'])
        
        for row in data:
            writer.writerow([
                row['iterasi'],
                f"{row['x']:.10f}",
                f"{row['y']:.10f}",
                f"{row['x_new']:.10f}",
                f"{row['y_new']:.10f}",
                f"{row['f1']:.10e}",
                f"{row['f2']:.10e}",
                f"{row['norm_F']:.10e}",
                f"{row['det_J']:.10e}",
                f"{row['delta_x']:.10e}",
                f"{row['delta_y']:.10e}",
                f"{row['error']:.10e}"
            ])
    
    print(f"\n✓ Data berhasil disimpan ke {filename}")

# PROGRAM UTAMA
if __name__ == "__main__":
    # Parameter
    x0 = 1.5
    y0 = 3.5
    epsilon = 0.000001
    
    # Jalankan metode Newton-Raphson
    x_sol, y_sol, iterations, data = newton_raphson_method(x0, y0, epsilon)

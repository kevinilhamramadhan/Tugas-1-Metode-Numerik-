import numpy as np

def f1(x, y):
    """Fungsi persamaan pertama"""
    return x**2 + x*y - 10

def f2(x, y):
    """Fungsi persamaan kedua"""
    return y + 3*x*y**2 - 57

def F_vector(x, y):
    """Vektor fungsi F = [f1, f2]"""
    return np.array([f1(x, y), f2(x, y)])

def approximate_jacobian(x2, y2, h=1e-8):
    """
    Aproksimasi matriks Jacobian menggunakan beda hingga (forward difference)
    """
    df1_dx = (f1(x2 + h, y2) - f1(x2, y2)) / h
    df2_dx = (f2(x2 + h, y2) - f2(x2, y2)) / h
    
    df1_dy = (f1(x2, y2 + h) - f1(x2, y2)) / h
    df2_dy = (f2(x2, y2 + h) - f2(x2, y2)) / h
    
    return np.array([
        [df1_dx, df1_dy],
        [df2_dx, df2_dy]
    ])

def secant_method_system(x0, y0, x1, y1, tol=1e-6, max_iter=100):
    """
    Metode Secant untuk sistem non-linear dua variabel.
    Menggunakan dua tebakan awal (x0, y0) dan (x1, y1).
    """
    print("Iter |     x        |     y        |   f1(x,y)     |   f2(x,y)")
    print("-------------------------------------------------------------")

    for i in range(max_iter):
        F1 = F_vector(x0, y0)
        F2 = F_vector(x1, y1)
        
        # Perubahan variabel dan fungsi
        dX = np.array([x1 - x0, y1 - y0])
        dF = F2 - F1
        
        # Cek apakah perbedaan kecil (mencegah pembagian nol)
        if np.linalg.norm(dF) < 1e-12:
            print("ΔF terlalu kecil, berhenti.")
            break
        
        # Aproksimasi Jacobian numerik
        J_approx = approximate_jacobian(x1, y1)
        
        # Hitung koreksi (menggunakan pendekatan Newton tetapi Jacobian aproksimatif)
        try:
            delta = np.linalg.solve(J_approx, -F2)
        except np.linalg.LinAlgError:
            print("Matriks Jacobian singular pada iterasi", i)
            break
        
        # Update nilai
        x_new = x1 + delta[0]
        y_new = y1 + delta[1]
        
        # Tampilkan iterasi
        print(f"{i+1:4d} | {x1:10.6f} | {y1:10.6f} | {F2[0]:12.6f} | {F2[1]:12.6f}")
        
        # Cek konvergensi
        if np.linalg.norm(delta) < tol:
            print("\nKonvergen pada iterasi ke-", i+1)
            return x_new, y_new
        
        # Geser nilai untuk iterasi berikutnya
        x0, y0 = x1, y1
        x1, y1 = x_new, y_new
    
    print("\nTidak konvergen setelah", max_iter, "iterasi.")
    return x1, y1

# ==== Eksekusi ====
x0, y0 = 1.0, 2.0   # tebakan awal pertama
x1, y1 = 2.0, 3.0   # tebakan awal kedua

root_x, root_y = secant_method_system(x0, y0, x1, y1)
print(f"\nSolusi aproksimasi: x = {root_x:.6f}, y = {root_y:.6f}")

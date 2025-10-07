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
    """Aproksimasi matriks Jacobian menggunakan beda hingga (forward difference)"""
    df1_dx = (f1(x2 + h, y2) - f1(x2, y2)) / h
    df2_dx = (f2(x2 + h, y2) - f2(x2, y2)) / h
    df1_dy = (f1(x2, y2 + h) - f1(x2, y2)) / h
    df2_dy = (f2(x2, y2 + h) - f2(x2, y2)) / h
    return np.array([
        [df1_dx, df1_dy],
        [df2_dx, df2_dy]
    ])

def secant_method_system(x0, y0, x1, y1, tol=1e-6, max_iter=100):
    """Metode Secant untuk sistem non-linear dua variabel"""
    print("Iter |     x        |     y        |     |Δ| (error)    |   f1(x,y)     |   f2(x,y)")
    print("-------------------------------------------------------------------------------")

    errors = []
    xs, ys = [x1], [y1]

    for i in range(max_iter):
        F2 = F_vector(x1, y1)
        J_approx = approximate_jacobian(x1, y1)

        try:
            delta = np.linalg.solve(J_approx, -F2)
        except np.linalg.LinAlgError:
            print("Matriks Jacobian singular pada iterasi", i)
            break

        x_new = x1 + delta[0]
        y_new = y1 + delta[1]
        error = np.linalg.norm(delta)
        errors.append(error)
        xs.append(x_new)
        ys.append(y_new)

        print(f"{i+1:4d} | {x1:10.6f} | {y1:10.6f} | {error:14.6e} | {F2[0]:12.6f} | {F2[1]:12.6f}")

        if error < tol:
            print("\nKonvergen pada iterasi ke-", i+1)
            rate = None
            if len(errors) >= 3:
                # Estimasi orde konvergensi p ≈ log(e_k+1/e_k) / log(e_k/e_k-1)
                e_k, e_prev, e_prev2 = errors[-1], errors[-2], errors[-3]
                rate = np.log(e_k / e_prev) / np.log(e_prev / e_prev2)
                print(f"Perkiraan orde konvergensi (p) ≈ {abs(rate):.3f}")
            return x_new, y_new, errors

        x0, y0 = x1, y1
        x1, y1 = x_new, y_new

    print("\nTidak konvergen setelah", max_iter, "iterasi.")
    return x1, y1, errors

# ==== Eksekusi ====
x0, y0 = 1.0, 1.0   # tebakan awal pertama
x1, y1 = 1.5, 2.0   # tebakan awal kedua

root_x, root_y, errors = secant_method_system(x0, y0, x1, y1)

print(f"\nSolusi aproksimasi: x = {root_x:.6f}, y = {root_y:.6f}")

# Analisis kecepatan (jumlah iterasi & penurunan galat)
print("\n--- Analisis Konvergensi ---")
for i, e in enumerate(errors, start=1):
    print(f"Iterasi {i}: error = {e:.6e}")

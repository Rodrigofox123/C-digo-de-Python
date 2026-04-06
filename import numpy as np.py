import numpy as np
import matplotlib.pyplot as plt

# ==============================
# DATOS
# ==============================
x = np.array([-0.9,-0.2,0.3,0.7,1.5,2.2,3.2,3.9,4.5,5.1,5.7,6.2])
y = np.array([1.841,4.872,4.757,3.873,1.625,1.128,7.048,18.689,35.375,59.621,92.723,128.008])

# ==============================
# METODO DE LAGRANGE
# ==============================
def lagrange(x, y, xp):
    n = len(x)
    yp = 0
    for i in range(n):
        L = 1
        for j in range(n):
            if i != j:
                L *= (xp - x[j]) / (x[i] - x[j])
        yp += y[i] * L
    return yp

# ==============================
# METODO DE NEWTON
# ==============================
def diferencias_divididas(x, y):
    n = len(x)
    coef = np.copy(y).astype(float)
    for j in range(1, n):
        coef[j:n] = (coef[j:n] - coef[j-1:n-1]) / (x[j:n] - x[0:n-j])
    return coef

def newton(x, coef, xp):
    n = len(coef)
    yp = coef[n-1]
    for k in range(1, n):
        yp = coef[n-1-k] + (xp - x[n-1-k]) * yp
    return yp

# ==============================
# EVALUACION EN x = 3.5
# ==============================
xp = 3.5

y_lagrange = lagrange(x, y, xp)
coef_newton = diferencias_divididas(x, y)
y_newton = newton(x, coef_newton, xp)

print("Evaluación en x = 3.5")
print("Lagrange:", y_lagrange)
print("Newton:", y_newton)

# ==============================
# GRAFICA
# ==============================
xx = np.linspace(min(x), max(x), 300)

yy_lagrange = [lagrange(x, y, xi) for xi in xx]
yy_newton = [newton(x, coef_newton, xi) for xi in xx]

plt.figure(figsize=(8,5))
plt.scatter(x, y, color='red', label='Datos')
plt.plot(xx, yy_lagrange, label='Lagrange', linestyle='--')
plt.plot(xx, yy_newton, label='Newton', linestyle=':')
plt.title("Interpolación Polinómica")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.legend()
plt.grid()
plt.show()
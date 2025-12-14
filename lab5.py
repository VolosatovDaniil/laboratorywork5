import math
import matplotlib.pyplot as plt
import random

# Функція для обчислення середнього значення
def calculate_mean(data):
    return sum(data) / len(data)

# Функція розрахунку коефіцієнтів регресії
def calculate_coefficients(x, y):
    n = len(x)
    mx = calculate_mean(x)
    my = calculate_mean(y)

    numerator = 0
    denom = 0

    for i in range(n):
        numerator += (x[i] - mx) * (y[i] - my)
        denom += (x[i] - mx) ** 2

    b1 = numerator / denom
    b0 = my - b1 * mx
    
    return b0, b1

# Функція для розрахунку передбачених значень
def predict(b0, b1, x_data):
    return [b0 + b1 * xi for xi in x_data]

# Функція розрахунку коефіцієнта детермінації
def calculate_r_squared(y_real, y_pred):
    mean_y = calculate_mean(y_real)
    ss_tot = 0
    ss_res = 0

    for i in range(len(y_real)):
        ss_tot += (y_real[i] - mean_y) ** 2
        ss_res += (y_real[i] - y_pred[i]) ** 2

    r2 = 1 - (ss_res / ss_tot)
    return r2

# Функція розрахунку кореляції для порівняння
def calculate_correlation(x, y):
    n = len(x)
    mx = calculate_mean(x)
    my = calculate_mean(y)
    numerator = sum([(x[i] - mx) * (y[i] - my) for i in range(n)])
    denom = math.sqrt(sum([(x[i] - mx)**2 for i in range(n)]) * sum([(y[i] - my)**2 for i in range(n)]))
    return numerator / denom


# Генерація даних
n_points = 50
X = [i for i in range(n_points)]
Y = [1.5 * x + 10 + random.uniform(-15, 15) for x in X]

# Розрахунок коефіцієнтів регресії
b0, b1 = calculate_coefficients(X, Y)
Y_pred = predict(b0, b1, X)

# Розрахунок коефіцієнта детермінації (R^2)
r2 = calculate_r_squared(Y, Y_pred)

# Аналіз залишків
residuals = [Y[i] - Y_pred[i] for i in range(n_points)]
mean_residual = calculate_mean(residuals)

# Перевірка зв'язку між R^2 та r (кореляцією)
r = calculate_correlation(X, Y)
r_squared_from_corr = r ** 2


# Вивід результатів
print("--- Результати Регресійного Аналізу ---")
print(f"Рівняння регресії: Y = {b0:.4f} + {b1:.4f} * X")
print(f"Коефіцієнт детермінації (R^2): {r2:.4f}")
print(f"Інтерпретація R^2: Модель пояснює {r2*100:.2f}% варіації даних.")
print("-" * 30)
print("--- Аналіз залишків ---")
print(f"Середнє значення залишків: {mean_residual:.10f}")
print("-" * 30)
print("--- Перевірка зв'язку R^2 та r ---")
print(f"Коефіцієнт кореляції (r): {r:.4f}")
print(f"Квадрат кореляції (r^2): {r_squared_from_corr:.4f}")
print(f"Розрахований R^2: {r2:.4f}")
if abs(r2 - r_squared_from_corr) < 1e-9:
    print("Висновок: R^2 дорівнює квадрату коефіцієнта кореляції.")


# Візуалізація
plt.figure(figsize=(12, 6))

# Графік 1: Регресійна модель
plt.subplot(1, 2, 1)
plt.scatter(X, Y, color='blue', label='Реальні дані', alpha=0.6)
plt.plot(X, Y_pred, color='red', linewidth=2, label=f'Регресія: Y={b0:.2f}+{b1:.2f}X')
plt.title("Лінійна регресія")
plt.xlabel("X (Пояснююча змінна)")
plt.ylabel("Y (Залежна змінна)")
plt.legend()
plt.grid(True)

# Графік 2: Залишки
plt.subplot(1, 2, 2)
plt.scatter(X, residuals, color='green', alpha=0.6)
plt.axhline(y=0, color='black', linestyle='--')
plt.title("Графік залишків")
plt.xlabel("X")
plt.ylabel("Залишок (Y_real - Y_pred)")
plt.grid(True)

plt.tight_layout()
plt.show()
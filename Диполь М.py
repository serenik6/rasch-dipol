import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

#ХОДНЫЕ ДАННЫЕ
f = 0.5e9        # частота, Гц
c = 3e8          # скорость света, м/с
lambda_wave = c / f  # длина волны
l_over_lambda = 0.7 
l = l_over_lambda * lambda_wave  # физическая длина одного плеча
k = 2 * np.pi / lambda_wave      # волновое число


#  ФУНКЦИЯ НОРМИРОВАННОЙ ХАРАКТЕРИСТИКИ НАПРАВЛЕННОСТИ F(θ) 
def F_theta(theta):
    kl = k * l
    cos_kl = np.cos(kl)
    cos_kl_cos_theta = np.cos(kl * np.cos(theta))
    sin_theta = np.sin(theta)

    # Обработка особенности при theta=0 и theta=pi
    mask = np.abs(sin_theta) < 1e-10
    result = np.zeros_like(theta, dtype=float)

    # Везде, кроме особенности
    valid = ~mask
    result[valid] = np.abs((cos_kl_cos_theta[valid] - cos_kl) / sin_theta[valid])

    # В точках особенности (theta=0 и pi) значение F(θ) = 0
    result[mask] = 0.0

    return result

# РАСЧЕТ МАКСИМАЛЬНОГО КНД D_max 
def integrand(theta):
    F = F_theta(theta)
    return F**2 * np.sin(theta)

# Интегрируем по θ от 0 до π
integral, error = quad(integrand, 0, np.pi)
D_max = 2 / integral  # D_max = 2 / ∫₀^π F²(θ) sinθ dθ

print(f"Максимальный КНД D_max (в разах): {D_max:.4f}")
print(f"Максимальный КНД D_max (в дБ): {10 * np.log10(D_max):.2f} дБ")

# ПОСТРОЕНИЕ ГРАФИКОВ 
theta_deg = np.linspace(0, 180, 361)  # углы от 0 до 180 градусов
theta_rad = np.deg2rad(theta_deg)

F_values = F_theta(theta_rad)

#НОРМИРУЕМ F(θ)
F_normalized = F_values / np.max(F_values)

#Тогда D(θ) = F²_norm(θ) * D_max
D_values_linear = F_normalized**2 * D_max

with np.errstate(divide='ignore'):
    D_values_dB = np.where(D_values_linear > 0, 10 * np.log10(D_values_linear), -100.0)
D_values_dB = np.nan_to_num(D_values_dB, neginf=-100.0)

#График в декартовой системе координат (в разах)
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(theta_deg, D_values_linear, 'b-', linewidth=2)
plt.title('КНД D(θ) в разах (декартова)')
plt.xlabel('Угол θ (градусы)')
plt.ylabel('D(θ) (разы)')
plt.grid(True)
plt.ylim(0, D_max * 1.1)

# График в декартовой системе координат (в дБ) 
plt.subplot(1, 2, 2)
plt.plot(theta_deg, D_values_dB, 'r-', linewidth=2)
plt.title('КНД D(θ) в дБ (декартова)')
plt.xlabel('Угол θ (градусы)')
plt.ylabel('D(θ) (дБ)')
plt.grid(True)
plt.ylim(-120, 10 * np.log10(D_max) + 5)

plt.tight_layout()
plt.show()

# --- График в полярной системе координат (в разах) 
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1, polar=True)
plt.plot(theta_rad, D_values_linear, 'b-', linewidth=2)
plt.title('КНД D(θ) в разах (полярная)')
plt.ylim(0, D_max * 1.1)

#График в полярной системе координат (в дБ)
plt.subplot(1, 2, 2, polar=True)
plt.plot(theta_rad, D_values_dB, 'r-', linewidth=2)
plt.title('КНД D(θ) в дБ (полярная)')
plt.ylim(-40, 10 * np.log10(D_max) + 5)

plt.tight_layout()
plt.show()

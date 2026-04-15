import numpy as np
import matplotlib.pyplot as plt

# =========================
# Parámetros
# =========================
fs = 500           # frecuencia de muestreo [Hz]
T = 1              # duración [s]
t = np.linspace(0, T, fs*T, endpoint=False)

# =========================
# Señal
# =========================
f1 = 250
f2 = 1000

x1 = np.sin(2 * np.pi * f1 * t)
x2 = np.sin(2 * np.pi * f2 * t)
x = x1 + x2

# =========================
# FFT
# =========================
N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, d=1/fs)

n_mitad = N // 2
f_pos = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

print("Primeras muestras de la señal:")
print(x[:10])

# =========================
# Gráficas
# =========================
plt.figure(figsize=(10, 8))

plt.subplot(2, 1, 1)
plt.plot(t, x, 'o-')
plt.title("Señal muestreada")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.stem(f_pos, magnitud, basefmt=" ")
plt.title("Espectro de Frecuencias (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 250)
plt.grid(True)

plt.tight_layout()
plt.show()
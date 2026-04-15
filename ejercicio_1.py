import numpy as np
import matplotlib.pyplot as plt

# =========================
# Parámetros de la señal
# =========================
fs = 1000                    # frecuencia de muestreo [Hz]
T = 1                        # duración [s]
t = np.linspace(0, T, fs*T, endpoint=False)

f0 = 40                      # frecuencia de la señal [Hz]
x = np.sin(2 * np.pi * f0 * t)

# =========================
# FFT
# =========================
N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, d=1/fs)

# Solo parte positiva del espectro
n_mitad = N // 2
f_positivas = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

# Frecuencia dominante
indice_max = np.argmax(magnitud)
frecuencia_dominante = f_positivas[indice_max]

print("Frecuencia dominante:", frecuencia_dominante, "Hz")

# =========================
# Gráficas
# =========================
plt.figure(figsize=(10, 8))

plt.subplot(2, 1, 1)
plt.plot(t, x)
plt.title("Señal en el tiempo")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 1, 2)
plt.stem(f_positivas, magnitud, basefmt=" ")
plt.title("Espectro de Frecuencias (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 100)
plt.grid(True)

plt.tight_layout()
plt.show()
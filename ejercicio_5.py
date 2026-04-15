import numpy as np
import matplotlib.pyplot as plt

# =========================
# Parámetros
# =========================
fs = 1000          # frecuencia de muestreo [Hz]
T = 1              # duración [s]
t = np.linspace(0, T, fs*T, endpoint=False)

# =========================
# Frecuencia aleatoria
# =========================
f_desconocida = np.random.randint(50, 201)   # entre 50 y 200 Hz
x = np.sin(2 * np.pi * f_desconocida * t)

# =========================
# FFT
# =========================
N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, d=1/fs)

n_mitad = N // 2
f_pos = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

# Frecuencia dominante
indice_max = np.argmax(magnitud)
frecuencia_dominante = f_pos[indice_max]

print("Frecuencia generada aleatoriamente:", f_desconocida, "Hz")
print("Frecuencia dominante detectada con FFT:", frecuencia_dominante, "Hz")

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
plt.stem(f_pos, magnitud, basefmt=" ")
plt.title("Espectro de Frecuencias (FFT)")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 250)
plt.grid(True)

plt.tight_layout()
plt.show()

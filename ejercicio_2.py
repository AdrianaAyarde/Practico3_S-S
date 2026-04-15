import numpy as np
import matplotlib.pyplot as plt

# =========================
# Parámetros
# =========================
fs = 1000          # frecuencia de muestreo [Hz]
T = 1              # duración [s]
t = np.linspace(0, T, fs*T, endpoint=False)

# =========================
# Señales
# =========================
x_limpia = np.sin(2 * np.pi * 60 * t)
ruido = 0.5 * np.random.randn(len(t))
x_ruido = x_limpia + ruido

# =========================
# FFT señal limpia
# =========================
N = len(x_limpia)
X1 = np.fft.fft(x_limpia)
f = np.fft.fftfreq(N, d=1/fs)

n_mitad = N // 2
f_pos = f[:n_mitad]
mag1 = np.abs(X1[:n_mitad]) * 2 / N

# =========================
# FFT señal con ruido
# =========================
X2 = np.fft.fft(x_ruido)
mag2 = np.abs(X2[:n_mitad]) * 2 / N

# =========================
# Frecuencia dominante
# =========================
indice_max = np.argmax(mag2)
frecuencia_principal = f_pos[indice_max]

print("Frecuencia principal de la señal con ruido:", frecuencia_principal, "Hz")

# =========================
# Gráficas
# =========================
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.plot(t, x_limpia)
plt.title("Señal original (60 Hz)")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(t, x_ruido)
plt.title("Señal con ruido")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 3)
plt.stem(f_pos, mag1, basefmt=" ")
plt.title("FFT de la señal original")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 150)
plt.grid(True)

plt.subplot(2, 2, 4)
plt.stem(f_pos, mag2, basefmt=" ")
plt.title("FFT de la señal con ruido")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 150)
plt.grid(True)

plt.tight_layout()
plt.show()
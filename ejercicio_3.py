import numpy as np
import matplotlib.pyplot as plt

# =========================
# Parámetros
# =========================
fs = 1000          # frecuencia de muestreo [Hz]
T = 1              # duración [s]
t = np.linspace(0, T, fs*T, endpoint=False)

# =========================
# Señal compuesta
# =========================
f1 = 50
f2 = 200
x = np.sin(2 * np.pi * f1 * t) + np.sin(2 * np.pi * f2 * t)

# =========================
# FFT de la señal original
# =========================
N = len(x)
X_fft = np.fft.fft(x)
frecuencias = np.fft.fftfreq(N, d=1/fs)

n_mitad = N // 2
f_pos = frecuencias[:n_mitad]
magnitud = np.abs(X_fft[:n_mitad]) * 2 / N

# =========================
# Eliminar la frecuencia menor (50 Hz)
# =========================
X_filtrada = X_fft.copy()

# ancho pequeño alrededor de 50 Hz para eliminarla
banda = 5

for i in range(N):
    if abs(frecuencias[i] - f1) < banda or abs(frecuencias[i] + f1) < banda:
        X_filtrada[i] = 0

# Reconstrucción de la señal filtrada
x_filtrada = np.fft.ifft(X_filtrada).real

# FFT de la señal filtrada
magnitud_filtrada = np.abs(X_filtrada[:n_mitad]) * 2 / N

print("Frecuencias presentes en la señal original: 50 Hz y 200 Hz")
print("Se eliminó la componente de menor frecuencia: 50 Hz")

# =========================
# Gráficas
# =========================
plt.figure(figsize=(12, 10))

plt.subplot(2, 2, 1)
plt.plot(t, x)
plt.title("Señal original")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(t, x_filtrada, color='red')
plt.title("Señal filtrada (sin 50 Hz)")
plt.xlabel("Tiempo [s]")
plt.ylabel("Amplitud")
plt.grid(True)

plt.subplot(2, 2, 3)
plt.stem(f_pos, magnitud, basefmt=" ")
plt.title("Espectro de la señal original")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 300)
plt.grid(True)

plt.subplot(2, 2, 4)
plt.stem(f_pos, magnitud_filtrada, basefmt=" ")
plt.title("Espectro filtrado")
plt.xlabel("Frecuencia [Hz]")
plt.ylabel("Amplitud")
plt.xlim(0, 300)
plt.grid(True)

plt.tight_layout()
plt.show()
from pathlib import Path
import cv2
import numpy as np
import pytesseract
import re
from PIL import Image
from matplotlib import pyplot as plt

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # type: ignore

# Rutas relativas al proyecto, así funciona en cualquier ordenador
BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw" / "pagina.jpg"
PROCESSED = BASE / "data" / "processed"


def mostrar(pasos, figsize=(18, 6)):
    """Muestra varias imágenes una al lado de otra con su título."""
    fig, ejes = plt.subplots(1, len(pasos), figsize=figsize)
    for eje, (titulo, imagen) in zip(ejes, pasos):
        eje.imshow(imagen, cmap="gray")
        eje.set_title(titulo)
        eje.axis("off")
    plt.show()


def posiciones_lineas(perfil, minimo):
    """Agrupa los píxeles seguidos que superan el mínimo y devuelve el centro de cada línea."""
    indices = np.where(perfil > minimo)[0]
    grupos = []
    for i in indices:
        if grupos and i - grupos[-1][-1] <= 5:
            grupos[-1].append(i)
        else:
            grupos.append([i])
    return [int(np.mean(g)) for g in grupos]


# ---------- PASO 2: leer y preprocesar ----------
img = cv2.imread(str(RAW))
if img is None:
    raise FileNotFoundError(f"No se encuentra la imagen: {RAW}")
print("Tamaño (alto, ancho, canales):", img.shape)

# 1) Recorte: img[y1:y2, x1:x2] (primero filas, luego columnas)
recorte = img[145:1120, 118:1450]

# 2) Escala de grises
gris = cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY)

# 3) Ampliar x2 para que el texto pequeño se lea mejor
ampliada = cv2.resize(gris, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

# 4) Binarizar con Otsu (blanco o negro puro)
_, binaria = cv2.threshold(ampliada, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

mostrar([("Recorte", cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)),
         ("Gris", gris), ("Ampliada", ampliada), ("Binaria", binaria)], figsize=(18, 5))
cv2.imwrite(str(PROCESSED / "01_binaria.png"), binaria)

# ---------- PASO 2b: detectar la cuadrícula de la tabla ----------
# Invertimos (líneas y texto en blanco sobre negro): la morfología trabaja sobre lo blanco
_, invertida = cv2.threshold(gris, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
alto, ancho = invertida.shape

# "Pinceles" largos y finos: solo sobreviven los trazos tan largos como ellos
kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (ancho // 10, 1))
kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, alto // 10))
lineas_h = cv2.morphologyEx(invertida, cv2.MORPH_OPEN, kernel_h)
lineas_v = cv2.morphologyEx(invertida, cv2.MORPH_OPEN, kernel_v)

# Engordamos un poco las líneas porque el escaneo está ligeramente torcido
lineas_h = cv2.dilate(lineas_h, np.ones((7, 1), np.uint8))
lineas_v = cv2.dilate(lineas_v, np.ones((1, 7), np.uint8))

# Proyección: una línea de la tabla ocupa más de la mitad del ancho (o del alto)
filas_y = posiciones_lineas(lineas_h.sum(axis=1) / 255, ancho * 0.5)
columnas_x = posiciones_lineas(lineas_v.sum(axis=0) / 255, alto * 0.5)
print("Líneas horizontales (y):", filas_y)
print("Líneas verticales (x):", columnas_x)
print(f"La tabla tiene {len(filas_y) - 1} filas y {len(columnas_x) - 1} columnas")

# Dibujamos la cuadrícula detectada en rojo para comprobarla
cuadricula = recorte.copy()
for y in filas_y:
    cv2.line(cuadricula, (0, y), (ancho, y), (0, 0, 255), 2)
for x in columnas_x:
    cv2.line(cuadricula, (x, 0), (x, alto), (0, 0, 255), 2)

mostrar([("Líneas horizontales", lineas_h), ("Líneas verticales", lineas_v),
         ("Cuadrícula detectada", cv2.cvtColor(cuadricula, cv2.COLOR_BGR2RGB))])
cv2.imwrite(str(PROCESSED / "02_lineas.png"), cv2.bitwise_or(lineas_h, lineas_v))
cv2.imwrite(str(PROCESSED / "03_cuadricula.png"), cuadricula)

# ---------- PASO 3: OCR celda por celda ----------
# Quitamos las líneas de la tabla de la imagen invertida para medir cuánta "tinta" tiene cada celda
tinta = cv2.bitwise_and(invertida, cv2.bitwise_not(cv2.bitwise_or(lineas_h, lineas_v)))

MARGEN = 4  # píxeles que dejamos fuera para no coger el borde de la celda
tabla = []
for y1, y2 in zip(filas_y, filas_y[1:]):
    fila = []
    for x1, x2 in zip(columnas_x, columnas_x[1:]):
        # Si la celda casi no tiene tinta, está vacía: no la pasamos por el OCR
        # (así evitamos que invente caracteres a partir de manchas del papel)
        if cv2.countNonZero(tinta[y1 + MARGEN:y2 - MARGEN, x1 + MARGEN:x2 - MARGEN]) < 50:
            fila.append("")
            continue

        celda = gris[y1 + MARGEN:y2 - MARGEN, x1 + MARGEN:x2 - MARGEN]
        celda = cv2.resize(celda, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        # Un borde blanco alrededor ayuda a Tesseract a no cortar letras
        celda = cv2.copyMakeBorder(celda, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)

        texto = pytesseract.image_to_string(Image.fromarray(celda), config="--psm 6")
        fila.append(" ".join(texto.split()))  # una sola línea, sin espacios repetidos
    tabla.append(fila)

for fila in tabla:
    print(fila)

    
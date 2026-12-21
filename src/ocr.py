from pathlib import Path
import cv2
import pytesseract
from PIL import Image
from matplotlib import pyplot as plt

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"  # type: ignore

# Rutas relativas al proyecto, así funciona en cualquier ordenador
BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data" / "raw" / "pagina.jpg"
PROCESSED = BASE / "data" / "processed"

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

# Mostrar los pasos
pasos = [("Recorte", cv2.cvtColor(recorte, cv2.COLOR_BGR2RGB)),
         ("Gris", gris), ("Ampliada", ampliada), ("Binaria", binaria)]
fig, ejes = plt.subplots(1, 4, figsize=(18, 5))
for eje, (titulo, imagen) in zip(ejes, pasos):
    eje.imshow(imagen, cmap="gray")
    eje.set_title(titulo)
    eje.axis("off")
plt.show()

cv2.imwrite(str(PROCESSED / "01_binaria.png"), binaria)

# ---------- PASO 3: OCR ----------
pil_img = Image.fromarray(binaria)
texto = pytesseract.image_to_string(pil_img, config="--psm 6")
print(texto)
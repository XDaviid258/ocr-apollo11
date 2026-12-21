from pathlib import Path
import cv2
import numpy as np
import pytesseract
import re
import csv
import os
import shutil
from PIL import Image
from matplotlib import pyplot as plt

pytesseract.pytesseract.tesseract_cmd = (  # type: ignore
    os.environ.get("TESSERACT_CMD")
    or shutil.which("tesseract")
    or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)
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

    # ---------- PASO 4: limpiar y estructurar ----------
# Correcciones de errores que Tesseract comete siempre igual (comprobadas mirando la imagen)
CORRECCIONES = {
    "LOG SITE": "LDG SITE",  # la D la lee como O
    "REO:": "REQ:",          # la Q la lee como O
    "1bs": "",               # "71320.8lbs": la l la lee como 1 (y quitamos la unidad)
    " NM": "",               # quitamos la unidad (millas náuticas) para dejar solo números
    "‘": "",                 # manchas del papel
    "|": "",                 # restos de líneas de la tabla
}


def limpiar(texto):
    """Limpieza general de una celda."""
    for mal, bien in CORRECCIONES.items():
        texto = texto.replace(mal, bien)
    # El símbolo Δ (delta) lo lee como A, a, S u O: "AVX:", "avy:", "SV REQ:" -> "ΔVX:", "ΔVY:", "ΔV REQ:"
    texto = re.sub(r"\b[AaSsOo][Vv]+([XxYyZz]?)(?=\s*:|\s+REQ)",
                   lambda m: "ΔV" + m.group(1).upper(), texto)
    # Una duración no puede ser negativa: "-8 SEC" es en realidad ".8 SEC"
    texto = re.sub(r"-(\d+ SEC)", r".\1", texto)
    # Los guiones largos y bajos significan "sin dato": los quitamos
    texto = re.sub(r"[—_]+", "", texto)
    return " ".join(texto.split())


def extraer(texto, etiquetas):
    """Separa una celda tipo 'WT: 1 HP: 2 HA: 3' en {'WT': '1', 'HP': '2', 'HA': '3'}."""
    valores = {}
    for i, etiqueta in enumerate(etiquetas):
        siguientes = "|".join(re.escape(e) + r"\s*:" for e in etiquetas[i + 1:]) or "$"
        m = re.search(re.escape(etiqueta) + r"\s*:\s*(.*?)\s*(?=" + siguientes + "|$)", texto)
        valores[etiqueta] = m.group(1) if m else ""
    return valores


def separar_geti(texto):
    """'04:39:44.9 2.8 SEC 15.6 FPS' -> hora(s) GETI, duración del encendido y ΔVc."""
    horas = re.findall(r"\d+:\d+(?::\d+(?:\.\d+)?)?", texto)
    duracion = re.search(r"(?:\d+ MIN )?[\d.]+ SEC", texto)
    resto = texto[duracion.end():] if duracion else ""
    dvc = re.search(r"NOT AVAILABLE|[\d.]+", resto)
    return {
        "geti": "; ".join(horas),
        "burn_time": duracion.group(0) if duracion else "",
        "delta_vc_fps": dvc.group(0) if dvc else "",
    }, len(horas)


registros = []
contador_loi = 0
contador_mcc = 0
for fila in tabla[1:]:  # la fila 0 es la cabecera
    celdas = [limpiar(c) for c in fila]
    (maniobra, geti, _actitud, iluminacion, delta_v,
     ullage, tvc, refsmmat, peso, notas) = celdas
    tiempos, num_horas = separar_geti(geti)

    # Los subíndices se pierden ("LOI₁" sale "LOT," o "LOI,"), así que los reconstruimos:
    # - LOI: se numeran por orden de aparición
    # - MCC: cada fila tiene una hora por corrección (4 horas = MCC1 a MCC4, 3 horas = MCC5 a MCC7)
    if re.fullmatch(r"LO[IT],?", maniobra):
        contador_loi += 1
        maniobra = f"LOI{contador_loi}"
    elif maniobra.startswith("MIDCOURSE"):
        maniobra = f"MIDCOURSE CORRECTIONS MCC{contador_mcc + 1} to MCC{contador_mcc + num_horas}"
        contador_mcc += num_horas
    maniobra = maniobra.lstrip("*")  # el asterisco solo remite a la nota al pie

    dv = extraer(delta_v, ["ΔVX", "ΔVY", "ΔVZ", "ΔV REQ"])
    wt = extraer(peso, ["WT", "HP", "HA"])

    # Celdas con varios valores en líneas distintas: los separamos con "; "
    refsmmat = "; ".join(re.findall(r"PAD|PTC|LDG SITE|ENTRY|LIFT OFF|PLANE CHANGE", refsmmat))
    eventos = re.findall(r"(TLI|LOI|TEI|EI)\s*([+-])\s*(\d+)", notas)
    if eventos:
        notas = "; ".join(f"{e} {signo} {n}" for e, signo, n in eventos)

    registros.append({
        "burn_maneuver": maniobra,
        **tiempos,
        "lighting": iluminacion,
        "delta_vx": dv["ΔVX"], "delta_vy": dv["ΔVY"], "delta_vz": dv["ΔVZ"],
        "delta_v_req": dv["ΔV REQ"].replace(",", ""),
        "ullage": ullage,
        "tvc_mode": tvc,
        "refsmmat": refsmmat,
        "weight_lbs": wt["WT"], "hp_nm": wt["HP"], "ha_nm": wt["HA"],
        "remarks": notas,
    })

for r in registros:
    print(r)

# ---------- PASO 5: guardar el resultado ----------
OUTPUT = BASE / "output"
OUTPUT.mkdir(exist_ok=True)

# CSV con los datos limpios y estructurados (utf-8-sig para que Excel lo abra bien)
ruta_csv = OUTPUT / "csm_burn_schedule.csv"
with open(ruta_csv, "w", newline="", encoding="utf-8-sig") as f:
    escritor = csv.DictWriter(f, fieldnames=registros[0].keys())
    escritor.writeheader()
    escritor.writerows(registros)

# TXT con el texto en bruto de cada celda, para comparar antes/después de la limpieza
ruta_txt = OUTPUT / "ocr_bruto.txt"
with open(ruta_txt, "w", encoding="utf-8") as f:
    for i, fila in enumerate(tabla):
        f.write(f"--- Fila {i} ---\n")
        for celda in fila:
            f.write(celda + "\n")

print(f"Guardado {ruta_csv} ({len(registros)} filas)")
print(f"Guardado {ruta_txt}")
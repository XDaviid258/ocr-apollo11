# OCR de la tabla CSM Burn Schedule del Apolo 11

Actividad 1.4: identificación y extracción de datos con OCR. Se convierte una página escaneada del
[Apollo 11 Flight Plan](https://www.apollojournals.org/afj/ap11fj/a11-fplanindex.html)
(página 1-8, *Table 1-1 CSM Burn Schedule*) en un CSV estructurado usando OpenCV y PyTesseract.

## Estructura
data/raw/pagina.jpg            Imagen original
data/processed/                Imágenes procesadas (binaria, líneas detectadas, cuadrícula)
output/csm_burn_schedule.csv   Resultado final estructurado
output/ocr_bruto.txt           Texto en bruto leído por Tesseract en cada celda
src/ocr.py                     Código

## Requisitos e instalación
1. Instalar Tesseract OCR:
   - Windows: [instalador de UB-Mannheim](https://github.com/UB-Mannheim/tesseract/wiki)
   - macOS: `brew install tesseract`
   - Linux: `sudo apt install tesseract-ocr`
2. Instalar dependencias de Python:
   - Con uv: `uv sync`
   - Con pip: `pip install -r requirements.txt`

Si Tesseract está en otra ruta, se puede indicar con la variable de entorno `TESSERACT_CMD`.

## Ejecución
uv run src/ocr.py      (o: python src/ocr.py)

## Proceso
1. **Recorte** de la tabla para eliminar las marcas de las anillas.
2. **Escala de grises, ampliación x2 y binarización (Otsu).**
3. Primer OCR de la página completa: Tesseract lee línea a línea y **mezcla las columnas**,
   y las celdas vacías desaparecen, por lo que no se puede reconstruir la tabla.
4. **Detección de la cuadrícula** con apertura morfológica (kernels largos y finos) y
   proyecciones horizontales y verticales: 11 filas x 10 columnas.
5. **OCR celda por celda** sobre la imagen en gris, descartando celdas sin tinta.
6. **Limpieza con expresiones regulares** y separación de celdas compuestas en columnas.
7. Exportación a CSV.

## Problemas encontrados
- El símbolo **Δ** se lee como `A`, `a`, `S` u `O`.
- Confusiones de caracteres: `LDG` → `LOG`, `REQ` → `REO`, `lbs` → `1bs`, `.8` → `-8`.
- Los **subíndices** se pierden (`LOI₁` → `LOT,`); se reconstruyen por orden y,
  en las MCC, a partir del número de horas de cada fila.
- Las manchas del papel generan caracteres inventados en celdas vacías.
- La columna ATTITUDE está vacía en todas las filas y se descarta.
- Las correcciones son específicas de esta página; con otra tabla habría que adaptarlas.
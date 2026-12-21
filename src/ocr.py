import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe" # type: ignore

print("OpenCV:", cv2.__version__)
print("Tesseract:", pytesseract.get_tesseract_version())
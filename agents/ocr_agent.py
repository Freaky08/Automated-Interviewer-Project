import pytesseract
from PIL import Image


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

class OCRAgent:
    def extract(self, image):
        try:
            text = pytesseract.image_to_string(Image.open(image))
            return text.strip()
        except Exception as e:
            return f"OCR_ERROR: {str(e)}"

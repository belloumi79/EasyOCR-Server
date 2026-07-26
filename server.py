"""
EasyOCR Server for License Plate Recognition
Lightweight, fast, supports 80+ languages including Arabic

Usage:
  pip install -r requirements.txt
  python server.py
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import easyocr
import tempfile
import os
import sys
import cv2
import numpy as np

app = Flask(__name__)
CORS(app)

# Lazy-load EasyOCR reader
reader = None

def get_reader():
    global reader
    if reader is None:
        print("Loading EasyOCR models (ar + en)...", flush=True)
        reader = easyocr.Reader(['ar', 'en'], gpu=False)
        print("EasyOCR ready!", flush=True)
    return reader


def preprocess_image(img_path):
    """Preprocess image for better OCR: grayscale + CLAHE + denoise"""
    img = cv2.imread(img_path)
    if img is None:
        return img_path

    # Grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE (contrast enhancement)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(enhanced, h=10)

    # Save preprocessed
    out_path = img_path + '_preprocessed.png'
    cv2.imwrite(out_path, denoised)
    return out_path


@app.route('/', methods=['GET'])
def home():
    return jsonify({
        'service': 'EasyOCR License Plate Recognition',
        'status': 'running',
        'engine': 'EasyOCR',
        'languages': ['ar', 'en'],
        'endpoints': {
            'POST /ocr': 'Upload image for OCR',
            'GET /health': 'Health check'
        }
    })


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok', 'engine': 'EasyOCR'})


@app.route('/ocr', methods=['POST'])
def ocr_endpoint():
    """Accept image file, return OCR text with bounding boxes"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400

        file = request.files['file']
        if not file.filename:
            return jsonify({'error': 'Empty filename'}), 400

        # Save to temp file
        suffix = os.path.splitext(file.filename)[1] or '.jpg'
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            file.save(tmp.name)
            tmp_path = tmp.name

        try:
            # Preprocess for better accuracy
            processed_path = preprocess_image(tmp_path)

            # Run EasyOCR
            reader = get_reader()
            results = reader.readtext(processed_path)

            detections = []
            texts = []
            for (bbox, text, confidence) in results:
                detections.append({
                    'text': text,
                    'confidence': round(float(confidence), 4),
                    'bbox': bbox
                })
                texts.append(text)

            # Combine all detected text
            full_text = ' '.join(texts)

            # Clean up preprocessed file
            if processed_path != tmp_path and os.path.exists(processed_path):
                os.unlink(processed_path)

            return jsonify({
                'text': full_text,
                'detections': detections,
            })
        finally:
            os.unlink(tmp_path)

    except Exception as e:
        print(f"OCR error: {e}", file=sys.stderr)
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting EasyOCR server on port {port}")
    # Pre-load models at startup
    get_reader()
    app.run(host='0.0.0.0', port=port, debug=False)

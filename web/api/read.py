"""POST a picture here. /api/read finds every digit; /api/read?mode=draw compares both models."""
import io
import json
import sys
import warnings
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reader"))

import numpy as np
from PIL import Image

import network
from photo import SURE, load_photo, read_photo
from preprocessing import centre, shrink

MAX_BYTES = 4_500_000   # Vercel's own limit
Image.MAX_IMAGE_PIXELS = 30_000_000
warnings.simplefilter("error", Image.DecompressionBombWarning)

BASELINE = network.load("baseline_cnn")
IMPROVED = network.load("improved_cnn")


def read_page(data):
    photo = load_photo(io.BytesIO(data))
    lines = read_photo(photo, lambda images: network.improved(images, IMPROVED))
    return {
        "width": photo.width, "height": photo.height,
        "lines": [[[{"box": [int(side) for side in digit.box], "value": digit.value,
                     "confidence": round(digit.confidence, 3), "sure": digit.confidence >= SURE}
                    for digit in number] for number in line] for line in lines],
    }


def read_drawing(data, auto_centre):
    drawing = Image.open(io.BytesIO(data)).convert("L").resize((280, 280))
    drawing = np.array(drawing)
    image = (centre(drawing) if auto_centre else shrink(drawing))[np.newaxis]
    return {"original": network.baseline(image, BASELINE)[0].round(4).tolist(),
            "improved": network.improved(image, IMPROVED)[0].round(4).tolist()}


class handler(BaseHTTPRequestHandler):
    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if not 0 < length <= MAX_BYTES:
            return self.reply(413 if length > MAX_BYTES else 400, {"error": "Send one picture under 4.5 MB."})
        data = self.rfile.read(length)
        query = parse_qs(urlparse(self.path).query)
        try:
            if query.get("mode") == ["draw"]:
                result = read_drawing(data, query.get("centre") != ["0"])
            else:
                result = read_page(data)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError,
                Image.DecompressionBombWarning):
            return self.reply(400, {"error": "That file could not be opened as a picture."})
        self.reply(200, result)

    def reply(self, status, content):
        body = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

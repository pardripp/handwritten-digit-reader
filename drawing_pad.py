"""A small drawing pad for Streamlit (works with mouse, pen and touch)."""
import base64
import io

import numpy as np
import streamlit as st
from PIL import Image

HTML = """
<canvas width="280" height="280" role="img" aria-label="Drawing pad"></canvas>
<div class="buttons">
  <button id="undo" type="button">Undo</button>
  <button id="clear" type="button">Clear</button>
</div>
"""

CSS = """
canvas {
  display: block; width: 100%; max-width: 320px; aspect-ratio: 1;
  background: #000; border-radius: 12px; cursor: crosshair;
  border: 1px solid var(--st-border-color);
  box-sizing: border-box;
  touch-action: none;  /* draw instead of scrolling on phones */
}
.buttons { display: flex; gap: 8px; max-width: 320px; margin-top: 10px; }
button {
  flex: 1; padding: 10px; font: inherit; cursor: pointer; border-radius: 8px;
  color: var(--st-text-color); background: var(--st-secondary-background-color);
  border: 1px solid var(--st-border-color);
}
button:hover { border-color: var(--st-primary-color); }
"""

JS = """
export default function ({ parentElement, setStateValue }) {
  const canvas = parentElement.querySelector("canvas");
  canvas.send = (image) => setStateValue("image", image);

  // Streamlit calls this again on every rerun, so only set things up once
  if (canvas.ready) return;
  canvas.ready = true;

  const ctx = canvas.getContext("2d");
  let strokes = [];
  let current = null;

  function redraw() {
    ctx.fillStyle = "#000";
    ctx.fillRect(0, 0, 280, 280);
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 22;
    ctx.lineCap = ctx.lineJoin = "round";
    for (const points of strokes) {
      ctx.beginPath();
      ctx.moveTo(...points[0]);
      for (const point of points) ctx.lineTo(...point);
      ctx.stroke();
    }
  }

  function position(event) {
    const box = canvas.getBoundingClientRect();
    return [(event.clientX - box.left) * 280 / box.width,
            (event.clientY - box.top) * 280 / box.height];
  }

  const send = () => canvas.send(strokes.length ? canvas.toDataURL("image/png") : null);

  canvas.onpointerdown = (event) => {
    if (current || event.button !== 0) return;
    canvas.setPointerCapture(event.pointerId);
    current = { id: event.pointerId, points: [position(event)] };
    strokes.push(current.points);
    redraw();
  };
  canvas.onpointermove = (event) => {
    if (!current || event.pointerId !== current.id) return;
    current.points.push(position(event));
    redraw();
  };
  canvas.onpointerup = canvas.onpointercancel = (event) => {
    if (!current || event.pointerId !== current.id) return;
    current = null;
    send();
  };
  parentElement.querySelector("#undo").onclick = () => { strokes.pop(); redraw(); send(); };
  parentElement.querySelector("#clear").onclick = () => { strokes = []; redraw(); send(); };

  redraw();
}
"""

_pad = st.components.v2.component("drawing_pad", html=HTML, css=CSS, js=JS)


def drawing_pad(key="pad"):
    """Show the pad. Returns a 280x280 array (0 black, 255 white), or None if empty."""
    result = _pad(key=key, default={"image": None}, on_image_change=lambda: None)
    if not result.image:
        return None
    png = base64.b64decode(result.image.split(",", 1)[1])
    return np.array(Image.open(io.BytesIO(png)).convert("L"))

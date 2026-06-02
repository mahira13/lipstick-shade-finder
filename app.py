"""
app.py — Hugging Face Spaces / Gradio demo
Lipstick Shade Finder
"""

from __future__ import annotations

import logging
import numpy as np
import gradio as gr
from PIL import Image

from lip_detector import LipDetector
from color_analyzer import LipColorAnalyzer, DetectedShade, ProductMatch

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

detector  = LipDetector()
analyzer  = LipColorAnalyzer(n_recommendations=5)


def _swatch_html(hex_code: str, size: int = 28) -> str:
    return (
        f'<span style="display:inline-block;width:{size}px;height:{size}px;'
        f'border-radius:50%;background:{hex_code};'
        f'border:2px solid #ccc;vertical-align:middle;margin-right:6px;"></span>'
    )


def _build_results_html(
    shade: DetectedShade,
    matches: list[ProductMatch],
) -> str:
    rows = ""
    for i, m in enumerate(matches, 1):
        badge_color = {
            "Exact match":  "#1B5E20",
            "Very close":   "#1565C0",
            "Similar shade":"#E65100",
            "Same family":  "#555",
        }.get(m.similarity_label, "#555")

        rows += f"""
        <tr style="border-bottom:1px solid #f0f0f0;">
          <td style="padding:10px 8px;font-weight:600;color:#333;">{i}</td>
          <td style="padding:10px 8px;">
            {_swatch_html(m.hex_code)}
            <strong>{m.brand}</strong>
          </td>
          <td style="padding:10px 8px;color:#555;">{m.product_name}</td>
          <td style="padding:10px 8px;">
            <em>{m.shade_name}</em><br>
            <span style="font-size:11px;color:#888;">{m.hex_code}</span>
          </td>
          <td style="padding:10px 8px;">
            <span style="background:{badge_color};color:#fff;padding:2px 8px;
              border-radius:12px;font-size:11px;white-space:nowrap;">
              {m.similarity_label}
            </span>
          </td>
          <td style="padding:10px 8px;">
            <a href="{m.buy_url}" target="_blank"
               style="background:#C2185B;color:#fff;padding:5px 12px;
               border-radius:6px;text-decoration:none;font-size:12px;
               white-space:nowrap;">
              🛍 Shop
            </a>
          </td>
        </tr>"""

    detected_block = f"""
    <div style="background:#FFF8F9;border:1px solid #F8BBD0;border-radius:10px;
                padding:16px 20px;margin-bottom:20px;">
      <div style="font-size:13px;color:#888;margin-bottom:6px;">DETECTED SHADE</div>
      <div style="display:flex;align-items:center;gap:12px;">
        {_swatch_html(shade.hex_code, 44)}
        <div>
          <div style="font-size:20px;font-weight:700;color:#333;">{shade.hex_code}</div>
          <div style="font-size:14px;color:#C2185B;text-transform:capitalize;">
            {shade.name}
          </div>
        </div>
      </div>
    </div>"""

    table = f"""
    <div style="font-size:15px;font-weight:600;color:#333;margin-bottom:10px;">
      🎯 Closest matching shades you can buy
    </div>
    <div style="overflow-x:auto;">
    <table style="width:100%;border-collapse:collapse;font-size:13px;">
      <thead>
        <tr style="background:#FCE4EC;color:#880E4F;">
          <th style="padding:10px 8px;text-align:left;">#</th>
          <th style="padding:10px 8px;text-align:left;">Brand</th>
          <th style="padding:10px 8px;text-align:left;">Product</th>
          <th style="padding:10px 8px;text-align:left;">Shade</th>
          <th style="padding:10px 8px;text-align:left;">Match</th>
          <th style="padding:10px 8px;text-align:left;">Buy</th>
        </tr>
      </thead>
      <tbody>{rows}</tbody>
    </table>
    </div>"""

    return detected_block + table


def process(image: np.ndarray) -> tuple[np.ndarray | None, str]:
    if image is None:
        return None, "<p style='color:#888;'>Upload a photo to get started.</p>"

    pil = Image.fromarray(image)
    region = detector.extract(pil)

    if region is None:
        return image, (
            "<div style='padding:16px;background:#FFF3E0;border-radius:8px;"
            "border-left:4px solid #FF9800;'>"
            "<strong>No face detected.</strong><br>"
            "Try a clear, front-facing photo with good lighting.</div>"
        )

    shade, matches = analyzer.analyze(region.lip_image)

    if shade is None or not matches:
        return region.annotated, (
            "<div style='padding:16px;background:#FFF3E0;border-radius:8px;"
            "border-left:4px solid #FF9800;'>"
            "<strong>Could not extract lip colour.</strong><br>"
            "Make sure lips are visible and not obscured.</div>"
        )

    html = _build_results_html(shade, matches)
    return region.annotated, html


# ── UI ────────────────────────────────────────────────────────────────────────

css = """
.gradio-container { max-width: 960px !important; }
footer { display: none !important; }
"""

with gr.Blocks(
    title="💄 Lipstick Shade Finder",
    theme=gr.themes.Soft(primary_hue="pink", neutral_hue="slate"),
    css=css,
) as demo:

    gr.HTML("""
    <div style="text-align:center;padding:24px 0 8px;">
      <div style="font-size:36px;margin-bottom:8px;">💄</div>
      <h1 style="font-size:26px;font-weight:700;color:#880E4F;margin:0;">
        Lipstick Shade Finder
      </h1>
      <p style="color:#666;margin:8px 0 0;font-size:15px;">
        Upload any photo — we detect the lip colour and find matching
        lipsticks you can actually buy.
      </p>
    </div>
    """)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1):
            inp = gr.Image(
                label="Upload photo",
                type="numpy",
                height=360,
                sources=["upload", "webcam"],
            )
            btn = gr.Button("Find My Shade 💄", variant="primary", size="lg")

            gr.HTML("""
            <div style="margin-top:12px;padding:12px;background:#FFF8F9;
                        border-radius:8px;font-size:12px;color:#888;line-height:1.6;">
              <strong>Tips for best results:</strong><br>
              ✓ Clear front-facing photo<br>
              ✓ Good lighting, lips fully visible<br>
              ✓ Works with any skin tone<br>
              ✓ Works on selfies, portraits, magazine photos
            </div>
            """)

        with gr.Column(scale=1):
            out_img = gr.Image(
                label="Detected lip region",
                height=260,
                interactive=False,
            )
            out_html = gr.HTML(
                value="<p style='color:#aaa;text-align:center;padding:40px;'>Results appear here</p>"
            )

    btn.click(fn=process, inputs=inp, outputs=[out_img, out_html])
    inp.change(fn=process, inputs=inp, outputs=[out_img, out_html])

    gr.HTML("""
    <div style="margin-top:24px;padding:16px 20px;background:#f9f9f9;
                border-radius:8px;font-size:12px;color:#888;line-height:1.7;">
      <strong>How it works:</strong>
      Lip landmarks are detected using <strong>MediaPipe Face Mesh</strong> (478 points).
      Dominant colour is extracted with <strong>K-Means clustering</strong> on masked lip pixels.
      Matching shades are found using <strong>CIELAB Delta-E colour distance</strong>
      — the same metric used in professional colour science — against a curated database
      of 60+ real lipstick products across MAC, NARS, Charlotte Tilbury, Maybelline,
      Fenty Beauty, NYX, L'Oréal, Huda Beauty, Rare Beauty, Dior, and Chanel.
      <br><br>
      Originally built as a Python experiment in 2020. Rebuilt in 2026.
      <a href="https://github.com/mahira13/lipstick-shade-finder"
         style="color:#C2185B;">View on GitHub →</a>
    </div>
    """)

if __name__ == "__main__":
    demo.launch()

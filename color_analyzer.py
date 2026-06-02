"""
color_analyzer.py
-----------------
Extracts dominant lip colour from a masked lip image using K-Means,
then finds the closest matching real lipstick shades from a curated
product dataset using CIELAB colour distance (Delta-E) — which matches
human colour perception far better than RGB Euclidean distance.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def _rgb_to_lab(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    """Convert RGB (0-255) to CIELAB using simple matrix math (no extra deps)."""
    r, g, b = [x / 255.0 for x in rgb]
    # Linearise
    def lin(c):
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = lin(r), lin(g), lin(b)
    # RGB -> XYZ (D65)
    X = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
    Y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
    Z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
    # XYZ -> LAB
    def f(t):
        return t ** (1/3) if t > 0.008856 else 7.787 * t + 16/116
    X /= 0.95047; Z /= 1.08883
    L = 116 * f(Y) - 16
    a = 500 * (f(X) - f(Y))
    b_ = 200 * (f(Y) - f(Z))
    return L, a, b_


def _delta_e(lab1, lab2) -> float:
    """Simple CIE76 Delta-E distance."""
    return sum((a - b) ** 2 for a, b in zip(lab1, lab2)) ** 0.5


@dataclass
class DetectedShade:
    hex_code: str
    rgb: tuple[int, int, int]
    name: str
    percent: float

    @property
    def css_color(self) -> str:
        return f"rgb({self.rgb[0]},{self.rgb[1]},{self.rgb[2]})"


@dataclass
class ProductMatch:
    brand: str
    product_name: str
    shade_name: str
    hex_code: str
    rgb: tuple[int, int, int]
    delta_e: float
    buy_url: str

    @property
    def css_color(self) -> str:
        return f"rgb({self.rgb[0]},{self.rgb[1]},{self.rgb[2]})"

    @property
    def similarity_label(self) -> str:
        if self.delta_e < 5:
            return "Exact match"
        elif self.delta_e < 12:
            return "Very close"
        elif self.delta_e < 20:
            return "Similar shade"
        else:
            return "Same family"


# ── Curated lipstick product dataset ─────────────────────────────────────────
# Each entry: (brand, product, shade_name, hex, buy_search_query)
# Covers: nudes, pinks, reds, berries, corals, mauves, plums, oranges
LIPSTICK_PRODUCTS = [
    # NUDES & BROWNS
    ("MAC", "Matte Lipstick", "Velvet Teddy",        "#875049", "MAC Velvet Teddy lipstick"),
    ("MAC", "Matte Lipstick", "Whirl",               "#7B4F47", "MAC Whirl matte lipstick"),
    ("MAC", "Matte Lipstick", "Taupe",               "#917066", "MAC Taupe matte lipstick"),
    ("NARS", "Lipstick", "Dolce Vita",               "#C0786B", "NARS Dolce Vita lipstick"),
    ("Charlotte Tilbury", "Matte Revolution", "Pillow Talk", "#C68070", "Charlotte Tilbury Pillow Talk lipstick"),
    ("Charlotte Tilbury", "Matte Revolution", "In Love With Olivia", "#C49284", "Charlotte Tilbury In Love With Olivia"),
    ("Maybelline", "SuperStay Matte Ink", "Pioneer",  "#9C6B55", "Maybelline SuperStay Pioneer lipstick"),
    ("L'Oréal", "Colour Riche", "Fairest Nude",      "#C69B7B", "Loreal Fairest Nude lipstick"),
    ("Huda Beauty", "Power Bullet Matte", "Honeymoon", "#C08060", "Huda Beauty Honeymoon lipstick"),
    ("NYX", "Soft Matte Lip Cream", "Monte Carlo",   "#C08070", "NYX Soft Matte Monte Carlo"),

    # PINKS — LIGHT
    ("MAC", "Lipstick", "Snob",                      "#D4869A", "MAC Snob lipstick"),
    ("NARS", "Lipstick", "Schiap",                   "#E8658A", "NARS Schiap lipstick"),
    ("Charlotte Tilbury", "Matte Revolution", "Cosy Rosie", "#E0909A", "Charlotte Tilbury Cosy Rosie"),
    ("Maybelline", "Color Sensational", "Pink Icing", "#F0A0B0", "Maybelline Pink Icing lipstick"),
    ("L'Oréal", "Colour Riche", "Tickled Pink",      "#E898A8", "Loreal Tickled Pink lipstick"),
    ("NYX", "Butter Lip Gloss", "Strawberry Cheesecake", "#F0A8B0", "NYX Strawberry Cheesecake lip gloss"),
    ("Rare Beauty", "Soft Pinch Tinted Lip Oil", "Hope", "#E8A0A8", "Rare Beauty Hope lip oil"),

    # PINKS — DEEP / HOT
    ("MAC", "Lipstick", "Girl About Town",           "#C8386A", "MAC Girl About Town lipstick"),
    ("NARS", "Lipstick", "Satin Chic",               "#C04878", "NARS Satin Chic lipstick"),
    ("Charlotte Tilbury", "Matte Revolution", "Very Victoria", "#D06080", "Charlotte Tilbury Very Victoria"),
    ("NYX", "Soft Matte Lip Cream", "Paris",         "#D05878", "NYX Soft Matte Paris"),
    ("Fenty Beauty", "Stunna Lip Paint", "Unlocked", "#C84870", "Fenty Beauty Unlocked lip paint"),
    ("Huda Beauty", "Power Bullet Matte", "Bombshell", "#C03868", "Huda Beauty Bombshell"),

    # REDS
    ("MAC", "Matte Lipstick", "Ruby Woo",            "#B80C09", "MAC Ruby Woo lipstick"),
    ("NARS", "Lipstick", "Heat Wave",                "#B82020", "NARS Heat Wave lipstick"),
    ("Charlotte Tilbury", "Matte Revolution", "Red Carpet Red", "#C01820", "Charlotte Tilbury Red Carpet Red"),
    ("L'Oréal", "Colour Riche", "True Red",          "#C01828", "Loreal True Red lipstick"),
    ("Maybelline", "SuperStay Matte Ink", "Lover",   "#B01020", "Maybelline SuperStay Lover"),
    ("NYX", "Soft Matte Lip Cream", "Amsterdam",     "#B81828", "NYX Soft Matte Amsterdam"),
    ("Dior", "Rouge Dior", "999 Matte",              "#C81020", "Dior Rouge 999 Matte lipstick"),
    ("Chanel", "Rouge Allure", "Pirate",             "#B00010", "Chanel Pirate lipstick"),
    ("Fenty Beauty", "Stunna Lip Paint", "Uncensored", "#B80818", "Fenty Beauty Uncensored red"),
    ("Rare Beauty", "Kind Words Matte Lip", "Admire", "#C02030", "Rare Beauty Admire lipstick"),

    # CORALS & ORANGES
    ("MAC", "Lipstick", "Lady Danger",               "#E84030", "MAC Lady Danger lipstick"),
    ("NARS", "Lipstick", "Jungle Red",               "#D83820", "NARS Jungle Red lipstick"),
    ("L'Oréal", "Colour Riche", "Coral Crave",       "#E07050", "Loreal Coral Crave lipstick"),
    ("Maybelline", "Color Sensational", "Coral Burst", "#E87858", "Maybelline Coral Burst"),
    ("NYX", "Soft Matte Lip Cream", "Cairo",         "#D06040", "NYX Soft Matte Cairo"),
    ("Charlotte Tilbury", "Matte Revolution", "Coral Winters", "#E08060", "Charlotte Tilbury Coral Winters"),
    ("Fenty Beauty", "Stunna Lip Paint", "Fuschia File", "#E05040", "Fenty Beauty Fuschia File coral"),
    ("Huda Beauty", "Power Bullet Matte", "Icon",    "#D87060", "Huda Beauty Icon coral lipstick"),

    # BERRIES & MAUVES
    ("MAC", "Matte Lipstick", "Diva",                "#702050", "MAC Diva matte lipstick"),
    ("NARS", "Lipstick", "Audacious Vera",           "#904060", "NARS Audacious Vera"),
    ("Charlotte Tilbury", "Matte Revolution", "Amazing Grace", "#A06070", "Charlotte Tilbury Amazing Grace"),
    ("NYX", "Soft Matte Lip Cream", "Prague",        "#905870", "NYX Soft Matte Prague"),
    ("L'Oréal", "Colour Riche", "Mauve Minute",      "#A07080", "Loreal Mauve Minute lipstick"),
    ("Maybelline", "Color Sensational", "Plum For Me", "#884060", "Maybelline Plum For Me"),
    ("Fenty Beauty", "Stunna Lip Paint", "Uninvited", "#983060", "Fenty Beauty Uninvited berry"),
    ("Rare Beauty", "Kind Words Matte Lip", "Grateful", "#A05870", "Rare Beauty Grateful mauve"),

    # DEEP PLUMS & WINE
    ("MAC", "Matte Lipstick", "Rebel",               "#602040", "MAC Rebel matte lipstick"),
    ("NARS", "Lipstick", "Train Bleu",               "#502038", "NARS Train Bleu lipstick"),
    ("Charlotte Tilbury", "Matte Revolution", "Lost Cherry", "#601838", "Charlotte Tilbury Lost Cherry"),
    ("NYX", "Soft Matte Lip Cream", "Copenhagen",    "#582040", "NYX Soft Matte Copenhagen"),
    ("Huda Beauty", "Power Bullet Matte", "Dark Angel", "#501030", "Huda Beauty Dark Angel plum"),
    ("Dior", "Rouge Dior", "964 Ambitious Matte",    "#601838", "Dior 964 Ambitious Matte lipstick"),
    ("Fenty Beauty", "Stunna Lip Paint", "Unlocked (Plum)", "#681840", "Fenty Beauty plum lip paint"),

    # NUDES — VERY LIGHT
    ("MAC", "Lipstick", "Creme d'Nude",              "#E0B09A", "MAC Creme dNude lipstick"),
    ("Charlotte Tilbury", "Matte Revolution", "Lucky Lucious Lou", "#D9A898", "Charlotte Tilbury Lucky Lucious Lou"),
    ("NARS", "Lipstick", "Cruising",                 "#D4A090", "NARS Cruising lipstick"),
    ("L'Oréal", "Colour Riche", "Blushing Berry",    "#D8A898", "Loreal Blushing Berry lipstick"),
    ("NYX", "Butter Lipstick", "Vanilla Cream Pie",  "#E8C0A8", "NYX Vanilla Cream Pie lipstick"),
]


def _hex_to_rgb(hex_code: str) -> tuple[int, int, int]:
    h = hex_code.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{r:02X}{g:02X}{b:02X}"


def _build_search_url(query: str) -> str:
    import urllib.parse
    return "https://www.google.com/search?q=" + urllib.parse.quote_plus(query + " buy online")


# Pre-compute LAB for all products once at import time
_PRODUCT_DB: list[tuple] = []
for _entry in LIPSTICK_PRODUCTS:
    _brand, _product, _shade, _hex, _query = _entry
    _rgb = _hex_to_rgb(_hex)
    _lab = _rgb_to_lab(_rgb)
    _url = _build_search_url(_query)
    _PRODUCT_DB.append((_brand, _product, _shade, _hex, _rgb, _lab, _url))


class LipColorAnalyzer:
    """
    Extracts dominant lip colour and finds matching real lipstick products.

    Usage
    -----
    analyzer = LipColorAnalyzer()
    shade, matches = analyzer.analyze(lip_image_rgb)
    print(shade.hex_code)
    for m in matches:
        print(m.brand, m.product_name, m.shade_name, m.buy_url)
    """

    def __init__(self, n_recommendations: int = 5) -> None:
        self.n_recommendations = n_recommendations

    def analyze(
        self,
        lip_image: np.ndarray,
    ) -> tuple[Optional[DetectedShade], list[ProductMatch]]:
        """
        Parameters
        ----------
        lip_image : RGB numpy array with background pixels zeroed out

        Returns
        -------
        (detected_shade, product_matches)
        """
        dominant = self._dominant_color(lip_image)
        if dominant is None:
            return None, []

        r, g, b = dominant
        hex_code = _rgb_to_hex(r, g, b)
        shade = DetectedShade(
            hex_code=hex_code,
            rgb=(r, g, b),
            name=self._color_family(r, g, b),
            percent=100.0,
        )

        matches = self._find_matches(r, g, b)
        return shade, matches

    def _dominant_color(self, image: np.ndarray) -> Optional[tuple[int, int, int]]:
        """K-Means on non-black pixels to find dominant lip colour."""
        flat = image.reshape(-1, 3).astype(np.float32)
        # Remove background (near-black) pixels
        mask = np.any(flat > 15, axis=1)
        pixels = flat[mask]

        if len(pixels) < 50:
            logger.warning("Too few lip pixels detected.")
            return None

        # Simple K-Means (k=3) — no sklearn needed, pure numpy
        best_center = self._kmeans_dominant(pixels, k=3)
        return (int(best_center[0]), int(best_center[1]), int(best_center[2]))

    @staticmethod
    def _kmeans_dominant(pixels: np.ndarray, k: int = 3, iters: int = 15) -> np.ndarray:
        """Lightweight K-Means in pure NumPy. Returns the largest cluster centre."""
        np.random.seed(42)
        idx = np.random.choice(len(pixels), k, replace=False)
        centers = pixels[idx].copy()

        for _ in range(iters):
            dists = np.linalg.norm(pixels[:, None] - centers[None], axis=2)
            labels = np.argmin(dists, axis=1)
            new_centers = np.array([
                pixels[labels == i].mean(axis=0) if (labels == i).any() else centers[i]
                for i in range(k)
            ])
            if np.allclose(centers, new_centers, atol=0.5):
                break
            centers = new_centers

        # Return centre of largest cluster
        dists = np.linalg.norm(pixels[:, None] - centers[None], axis=2)
        labels = np.argmin(dists, axis=1)
        counts = [(labels == i).sum() for i in range(k)]
        return centers[np.argmax(counts)]

    def _find_matches(self, r: int, g: int, b: int) -> list[ProductMatch]:
        """Find closest products by Delta-E distance in LAB space."""
        target_lab = _rgb_to_lab((r, g, b))
        scored = []
        for brand, product, shade, hex_code, rgb, lab, url in _PRODUCT_DB:
            de = _delta_e(target_lab, lab)
            scored.append((de, brand, product, shade, hex_code, rgb, url))

        scored.sort(key=lambda x: x[0])
        top = scored[:self.n_recommendations]

        return [
            ProductMatch(
                brand=brand,
                product_name=product,
                shade_name=shade,
                hex_code=hex_code,
                rgb=rgb,
                delta_e=round(de, 1),
                buy_url=url,
            )
            for de, brand, product, shade, hex_code, rgb, url in top
        ]

    @staticmethod
    def _color_family(r: int, g: int, b: int) -> str:
        """Heuristic colour family name for display."""
        h, s, v = LipColorAnalyzer._rgb_to_hsv(r, g, b)
        if v < 40:
            return "deep plum / wine"
        if s < 30:
            return "nude / neutral"
        if 0 <= h < 15 or h >= 345:
            return "red"
        if 15 <= h < 30:
            return "red-orange / coral"
        if 30 <= h < 45:
            return "coral / orange"
        if 300 <= h < 345:
            return "wine / burgundy"
        if 270 <= h < 300:
            return "plum / purple"
        if 240 <= h < 270:
            return "berry / mauve"
        if 200 <= h < 240:
            return "berry / deep pink"
        if 160 <= h < 200:
            return "mauve / rose"
        if 120 <= h < 160:
            return "pink / rose"
        if 90 <= h < 120:
            return "deep pink / hot pink"
        return "pink"

    @staticmethod
    def _rgb_to_hsv(r: int, g: int, b: int) -> tuple[float, float, float]:
        r_, g_, b_ = r / 255, g / 255, b / 255
        mx, mn = max(r_, g_, b_), min(r_, g_, b_)
        v = mx * 100
        s = (0 if mx == 0 else (mx - mn) / mx) * 100
        if mx == mn:
            h = 0.0
        elif mx == r_:
            h = (60 * ((g_ - b_) / (mx - mn))) % 360
        elif mx == g_:
            h = 60 * ((b_ - r_) / (mx - mn)) + 120
        else:
            h = 60 * ((r_ - g_) / (mx - mn)) + 240
        return h, s, v

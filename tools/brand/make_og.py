"""Imagen para compartir enlaces (Open Graph, 1200x630 a doble resolucion) con el isotipo y el fondo de marca.
Uso:  python tools/brand/make_og.py
"""
import sys
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools' / 'covers'))
from make_cover import F, gradient, glow  # noqa: E402

S = 2                      # factor de escala
W, H = 1200 * S, 630 * S


def cube(size):
    """Isotipo dibujado con poligonos a 4x y reducido (juntas del color del fondo)."""
    k = 4; n = size * k; u = n / 64
    im = Image.new('RGBA', (n, n), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * u, y * u) for x, y in pts]
    d.polygon(P([(32, 6), (54.5, 19), (32, 32), (9.5, 19)]), fill='#6EE7B7')
    d.polygon(P([(9.5, 19), (32, 32), (32, 58), (9.5, 45)]), fill='#10B981')
    d.polygon(P([(54.5, 19), (54.5, 45), (32, 58), (32, 32)]), fill='#047857')
    d.polygon(P([(54.5, 19), (54.5, 32), (43.25, 38.5), (43.25, 25.5)]), fill='#FBBF24')
    gap = (6, 40, 36, 255); w = int(1.8 * u)
    for a, b in [((43.25, 12.5), (20.75, 25.5)), ((20.75, 12.5), (43.25, 25.5)), ((9.5, 32), (32, 45)), ((20.75, 25.5), (20.75, 51.5)),
                 ((54.5, 32), (32, 45)), ((43.25, 25.5), (43.25, 51.5))]:
        d.line([(a[0] * u, a[1] * u), (b[0] * u, b[1] * u)], fill=gap, width=w)
    return im.resize((size, size), Image.LANCZOS)


def main(out):
    img = gradient((W, H), (0, 46, 40), (0, 66, 55)).convert('RGBA')
    img = glow(img, (W - 260 * S, 120 * S), 520 * S, (0, 108, 90), .55)
    img = glow(img, (60 * S, H - 40 * S), 360 * S, (0, 90, 74), .35)
    d = ImageDraw.Draw(img)
    x = 90 * S
    # tres puntos de la marca
    for i, c in enumerate(((139, 195, 74), (255, 160, 0), (239, 83, 80))):
        d.ellipse([x + i * 30 * S, 70 * S, x + i * 30 * S + 20 * S, 90 * S], fill=c + (255,))
    mk = cube(118 * S); img.alpha_composite(mk, (x - 8 * S, 128 * S))
    d.text((x + 128 * S, 146 * S), 'Nilson Rolando Garrido Asenjo', font=F('segoeuib.ttf', 46 * S), fill=(255, 255, 255))
    d.text((x + 130 * S, 208 * S), 'Mining Engineer  ·  Data Analyst', font=F('segoeuisl.ttf' if False else 'segoeui.ttf', 30 * S), fill=(125, 211, 175))
    d.line([x, 290 * S, x + 220 * S, 290 * S], fill=(125, 211, 175, 170), width=2 * S)
    ft = F('segoeuib.ttf', 62 * S)
    d.text((x, 322 * S), 'Construyo soluciones', font=ft, fill=(255, 255, 255))
    w1 = d.textlength('Construyo soluciones ', font=ft)
    d.text((x + w1, 322 * S), 'data-driven', font=ft, fill=(52, 211, 153))
    d.text((x, 396 * S), 'para la industria minera', font=ft, fill=(255, 255, 255))
    cx = x
    for t in ('Power BI', 'Python', 'Tableau', 'ML', 'Excel', 'Drones'):
        f = F('segoeuib.ttf', 22 * S); tw = d.textlength(t, font=f)
        d.rounded_rectangle([cx, 492 * S, cx + tw + 34 * S, 492 * S + 46 * S], radius=14 * S, fill=(6, 78, 59, 150), outline=(52, 211, 153, 170), width=2)
        d.text((cx + 17 * S, 492 * S + 8 * S), t, font=f, fill=(167, 243, 208))
        cx += tw + 34 * S + 14 * S
    d.text((x, 566 * S), 'nrgarridoa.github.io', font=F('segoeui.ttf', 24 * S), fill=(190, 230, 215))
    # franja de marca inferior
    for i in range(W):
        t = i / W; c = (int(16 + (52 - 16) * t), int(185 + (211 - 185) * t), int(129 + (153 - 129) * t))
        d.line([i, H - 5 * S, i, H], fill=c)
    img.convert('RGB').save(out, quality=88, optimize=True)
    print(out, img.size)


if __name__ == '__main__':
    main(ROOT / 'assets' / 'og-default.jpg')

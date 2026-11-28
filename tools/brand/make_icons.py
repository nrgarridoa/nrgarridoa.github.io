"""Genera los iconos de la marca (favicon, apple-touch, manifiesto) y la imagen para compartir enlaces
a partir del isotipo (cubo de bloques). Uso:  python tools/brand/make_icons.py
Requiere: playwright (chromium) y pillow.
"""
import io
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
FAV = ROOT / 'assets' / 'favicon'
BG = '#0B1120'

CUBE = ('<polygon points="32,6 54.5,19 32,32 9.5,19" fill="#6EE7B7"/><polygon points="9.5,19 32,32 32,58 9.5,45" fill="#10B981"/>'
        '<polygon points="54.5,19 54.5,45 32,58 32,32" fill="#047857"/><polygon points="54.5,19 54.5,32 43.25,38.5 43.25,25.5" fill="#FBBF24"/>'
        '<g stroke="{gap}" stroke-width="1.8" stroke-linecap="round" fill="none"><path d="M43.25 12.5 L20.75 25.5 M20.75 12.5 L43.25 25.5 '
        'M9.5 32 L32 45 M20.75 25.5 L20.75 51.5 M54.5 32 L32 45 M43.25 25.5 L43.25 51.5"/></g>')


def icon_svg(scale, rounded):
    """Cuadrado oscuro con el cubo centrado. scale: fraccion del lado que ocupa el cubo."""
    r = 14 if rounded else 0
    s = 64 * scale; o = (64 - s) / 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
            f'<rect width="64" height="64" rx="{r}" fill="{BG}"/>'
            f'<g transform="translate({o:.2f} {o:.2f}) scale({scale})">{CUBE.format(gap=BG)}</g></svg>')


POLYS = ('<polygon points="32,6 54.5,19 32,32 9.5,19" fill="#6EE7B7"/><polygon points="9.5,19 32,32 32,58 9.5,45" fill="#10B981"/>'
         '<polygon points="54.5,19 54.5,45 32,58 32,32" fill="#047857"/><polygon points="54.5,19 54.5,32 43.25,38.5 43.25,25.5" fill="#FBBF24"/>')
JUNTAS = 'M43.25 12.5 L20.75 25.5 M20.75 12.5 L43.25 25.5 M9.5 32 L32 45 M20.75 25.5 L20.75 51.5 M54.5 32 L32 45 M43.25 25.5 L43.25 51.5'


def mark_svg(gap=2.4):
    """Solo el cubo, con fondo transparente: las juntas son huecos reales (mascara), no lineas pintadas."""
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="2 2 60 60" width="64" height="64"><defs>'
            '<mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="64" height="64"><rect width="64" height="64" fill="#fff"/>'
            f'<path d="{JUNTAS}" stroke="#000" stroke-width="{gap}" stroke-linecap="round" fill="none"/></mask></defs>'
            f'<g mask="url(#m)">{POLYS}</g></svg>')


def png(page, svg, size):
    page.set_viewport_size({'width': size, 'height': size})
    page.set_content(f'<body style="margin:0;background:transparent"><div style="width:{size}px;height:{size}px">{svg.replace("width=\"64\" height=\"64\"", f"width=\"{size}\" height=\"{size}\"", 1)}</div></body>')
    return Image.open(io.BytesIO(page.screenshot(omit_background=True, clip={'x': 0, 'y': 0, 'width': size, 'height': size}))).convert('RGBA')


def main():
    # favicon vectorial: cuadrado redondeado oscuro, cubo al 78 %
    (FAV / 'favicon.svg').write_text(mark_svg(), encoding='utf-8')
    (FAV / 'favicon-base-ng.svg').write_text(mark_svg(), encoding='utf-8')
    with sync_playwright() as p:
        b = p.chromium.launch(); pg = b.new_page()
        png(pg, mark_svg(), 96).save(FAV / 'favicon-96x96.png')
        png(pg, icon_svg(0.74, False), 180).convert('RGB').save(FAV / 'apple-touch-icon.png')
        # maskable: el cubo dentro de la zona segura (60 %)
        png(pg, icon_svg(0.58, False), 192).convert('RGB').save(FAV / 'web-app-manifest-192x192.png')
        png(pg, icon_svg(0.58, False), 512).convert('RGB').save(FAV / 'web-app-manifest-512x512.png')
        ico = [png(pg, mark_svg(3.0 if n < 32 else 2.6), n) for n in (16, 32, 48)]
        ico[2].save(FAV / 'favicon.ico', format='ICO', sizes=[(16, 16), (32, 32), (48, 48)], append_images=ico[:2])
        b.close()
    print('iconos listos')


if __name__ == '__main__':
    main()

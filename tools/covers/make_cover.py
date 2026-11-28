"""Genera la portada de un curso (1280x640) con el mismo lenguaje visual que las portadas de proyectos:
panel izquierdo con titulo grande, tres puntos, tecnologias en color de acento y firma; panel derecho con una visualizacion del tema.

Uso:  python make_cover.py geologia  <salida.png>
Requiere: pillow, numpy, pandas, matplotlib. Para la visual de geologia lee los datos sinteticos del curso
(variable COURSE_DIR o argumento --course).
"""
import math, os, sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1280, 640
FONTS = Path(os.environ.get('WINDIR', 'C:/Windows')) / 'Fonts'
F = lambda name, size: ImageFont.truetype(str(FONTS / name), size)

THEMES = {
    'geologia': dict(top=(0, 52, 45), bottom=(0, 74, 62), panel_glow=(0, 108, 90), accent=(125, 211, 175), accent2=(167, 243, 208),
                     dots=((139, 195, 74), (255, 160, 0), (239, 83, 80)),
                     title=['Python para', 'Geología'], subtitle='De los datos de sondaje al mapa de leyes',
                     tools='Pandas  ·  GeoPandas  ·  Matplotlib  ·  Kriging'),
    'pbi': dict(top=(10, 28, 56), bottom=(17, 52, 98), panel_glow=(30, 86, 160), accent=(255, 214, 79), accent2=(170, 200, 245),
                dots=((242, 200, 17), (74, 144, 226), (160, 174, 192)),
                title=['Power BI', 'para Minería'], subtitle='Del dato operativo al dashboard',
                tools='DAX  ·  Power Query  ·  Modelado  ·  Reportes'),
    'python': dict(top=(22, 36, 44), bottom=(34, 58, 70), panel_glow=(30, 110, 120), accent=(240, 170, 110), accent2=(190, 220, 225),
                   dots=((111, 207, 151), (240, 170, 110), (130, 170, 230)),
                   title=['Python para', 'Minería'], subtitle='Análisis de datos y modelos para operaciones',
                   tools='Pandas  ·  Matplotlib  ·  scikit-learn  ·  Plotly'),
}


def gradient(size, top, bottom):
    w, h = size
    col = np.linspace(0, 1, h)[:, None, None]
    arr = (np.array(top)[None, None, :] * (1 - col) + np.array(bottom)[None, None, :] * col) * np.ones((1, w, 1))
    return Image.fromarray(arr.astype('uint8'), 'RGB')


def glow(base, center, radius, color, strength):
    layer = Image.new('RGBA', base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.ellipse([center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius], fill=color + (int(255 * strength),))
    layer = layer.filter(ImageFilter.GaussianBlur(radius / 2.2))
    return Image.alpha_composite(base.convert('RGBA'), layer)


def geology_panel(course_dir, size):
    """Mapa de planta con sondajes coloreados por ley de Au, superficie interpolada y un estereograma pequeno."""
    data = Path(course_dir) / 'data'
    collars = pd.read_csv(data / 'collars.csv')
    samples = pd.read_csv(data / 'samples.csv')
    struct = pd.read_csv(data / 'structures.csv')
    # posicion de cada muestra a lo largo de su traza (se exagera el alcance horizontal para que la traza se lea en el mapa)
    pts = []
    for _, c in collars.iterrows():
        s = samples[samples.hole_id == c.hole_id]
        az, dip = math.radians(c.azimuth), math.radians(abs(c.dip))
        for _, r in s.iterrows():
            m = (r.from_m + r.to_m) / 2
            hz = m * math.cos(dip) * 3.2
            pts.append((c.east + hz * math.sin(az), c.north + hz * math.cos(az), r.au_gpt))
    pts = np.array(pts)
    x0, x1 = pts[:, 0].min() - 60, pts[:, 0].max() + 60
    y0, y1 = pts[:, 1].min() - 60, pts[:, 1].max() + 60
    # superficie suave (promedio ponderado con nucleo gaussiano); es solo ilustrativa
    gx, gy = np.meshgrid(np.linspace(x0, x1, 170), np.linspace(y0, y1, 170))
    num = np.zeros_like(gx); den = np.zeros_like(gx) + 1e-9
    sig = 0.16 * max(x1 - x0, y1 - y0)
    for x, y, v in pts[::2]:
        k = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * sig ** 2))
        num += k * np.log1p(v * 3); den += k
    z = num / den
    cmap = LinearSegmentedColormap.from_list('au', ['#003A32', '#005C4C', '#0A8061', '#1FA06B', '#5DB760', '#B7C93A', '#F2B51D', '#F28C28'])
    norm = PowerNorm(gamma=2.1, vmin=z.min(), vmax=z.max())

    w, h = size
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.axis('off'); fig.patch.set_alpha(0)
    ax.contourf(gx, gy, z, levels=13, cmap=cmap, norm=norm, alpha=.8)
    ax.contour(gx, gy, z, levels=13, colors='white', linewidths=.55, alpha=.22)
    # cuadricula fina
    for gxv in np.linspace(x0, x1, 7)[1:-1]: ax.axvline(gxv, color='white', lw=.4, alpha=.08)
    for gyv in np.linspace(y0, y1, 8)[1:-1]: ax.axhline(gyv, color='white', lw=.4, alpha=.08)
    # trazas de sondaje: puntos por muestra
    big = pts[:, 2]
    ax.scatter(pts[:, 0], pts[:, 1], s=5 + 20 * np.clip(big, 0, 3) ** 1.1, c=big, cmap=cmap, norm=PowerNorm(gamma=.8, vmin=0, vmax=3.2), edgecolors='white', linewidths=.3, alpha=.92, zorder=4)
    ax.scatter(collars.east, collars.north, s=70, facecolors='#003A31', edgecolors='white', linewidths=1.6, zorder=6)
    for _, c in collars.iterrows():
        ax.annotate(c.hole_id, (c.east, c.north), xytext=(7, 7), textcoords='offset points', color='white', fontsize=7.2, fontfamily='Segoe UI', alpha=.9, zorder=7)
    fig.canvas.draw()
    img = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).copy()
    plt.close(fig)

    # estereograma (proyeccion equiareal de polos) en un circulo pequeno
    S = 150
    st = Image.new('RGBA', (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(st)
    d.ellipse([0, 0, S - 1, S - 1], fill=(0, 40, 34, 215), outline=(255, 255, 255, 120), width=2)
    for r in (.33, .66):
        rr = int(S / 2 * r); d.ellipse([S / 2 - rr, S / 2 - rr, S / 2 + rr, S / 2 + rr], outline=(255, 255, 255, 45), width=1)
    d.line([S / 2, 6, S / 2, S - 6], fill=(255, 255, 255, 45)); d.line([6, S / 2, S - 6, S / 2], fill=(255, 255, 255, 45))
    for _, r in struct.iterrows():
        trend = math.radians((r.strike + 90 + 180) % 360); plunge = 90 - r.dip
        rad = math.sqrt(2) * math.sin(math.radians(90 - plunge) / 2) / math.sqrt(2)
        px, py = S / 2 + rad * (S / 2 - 8) * math.sin(trend), S / 2 - rad * (S / 2 - 8) * math.cos(trend)
        d.ellipse([px - 2.4, py - 2.4, px + 2.4, py + 2.4], fill=(167, 243, 208, 235))
    img.alpha_composite(st, (w - S - 14, 14))
    return img


def _fig(size):
    w, h = size
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100); fig.patch.set_alpha(0)
    return fig


def _png(fig):
    fig.canvas.draw()
    img = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return img


def pbi_panel(size):
    """Maqueta de un tablero: tres indicadores, barras mensuales y una linea de tendencia."""
    w, h = size
    rng = np.random.default_rng(7)
    img = Image.new('RGBA', size, (6, 20, 44, 215)); d = ImageDraw.Draw(img)
    kpis = [('Producción', '1,86 Mt', '+4,2 %'), ('Ley Cu', '0,68 %', '+0,03'), ('Disponib.', '87,4 %', '-1,1 %')]
    kw = (w - 48) // 3
    for i, (lab, val, dl) in enumerate(kpis):
        x = 16 + i * (kw + 8)
        d.rounded_rectangle([x, 18, x + kw, 100], radius=12, fill=(255, 255, 255, 22), outline=(255, 255, 255, 40))
        d.text((x + 12, 26), lab, font=F('segoeui.ttf', 13), fill=(190, 210, 240))
        d.text((x + 12, 46), val, font=F('segoeuib.ttf', 24), fill=(255, 255, 255))
        d.text((x + 12, 78), dl, font=F('segoeuib.ttf', 13), fill=(242, 200, 17) if dl[0] == '+' else (255, 138, 120))
    fig = _fig((w - 32, 250)); ax = fig.add_axes([.07, .14, .9, .78]); ax.patch.set_alpha(0)
    m = np.arange(12); prod = 70 + 18 * np.sin(m / 2.2) + rng.normal(0, 4, 12); meta = np.full(12, 78)
    ax.bar(m, prod, color=['#F2C811' if v >= 78 else '#4A90E2' for v in prod], width=.62, zorder=3)
    ax.plot(m, meta, color='white', lw=1.4, ls='--', alpha=.7, zorder=4)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.tick_params(colors=(.7, .8, .95), labelsize=8, length=0); ax.set_xticks(m); ax.set_xticklabels(list('ENEFMAMJJASOND'[:0] or 'ENFMAMJJASON'))
    ax.set_yticks([0, 40, 80]); ax.grid(axis='y', color='white', alpha=.1, zorder=0)
    img.alpha_composite(_png(fig), (16, 112))
    fig = _fig((w - 32, 150)); ax = fig.add_axes([.07, .16, .9, .7]); ax.patch.set_alpha(0)
    x = np.arange(60); y = np.cumsum(rng.normal(.25, 1.1, 60)) + 40
    ax.fill_between(x, y, y.min() - 2, color='#4A90E2', alpha=.25); ax.plot(x, y, color='#7DB4FF', lw=2.2)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(axis='y', color='white', alpha=.1)
    img.alpha_composite(_png(fig), (16, 372))
    d.text((18, 366), 'Tendencia de ley', font=F('segoeui.ttf', 13), fill=(190, 210, 240))
    return img


def python_panel(size):
    """Distribucion de leyes (histograma con cola larga) y dispersion con ajuste."""
    w, h = size
    rng = np.random.default_rng(11)
    fig = _fig(size)
    img_bg = Image.new('RGBA', size, (14, 30, 38, 215))
    ax = fig.add_axes([.09, .56, .84, .36]); ax.patch.set_alpha(0)
    g = rng.lognormal(-1.6, .9, 900)
    ax.hist(g, bins=42, color='#6FCF97', alpha=.92, edgecolor=(0, 0, 0, .0))
    ax.axvline(np.mean(g), color='#F0AA6E', lw=2, ls='--'); ax.axvline(np.median(g), color='#82AAE6', lw=2, ls='--')
    ax.set_xlim(0, 1.6)
    ax2 = fig.add_axes([.09, .09, .84, .36]); ax2.patch.set_alpha(0)
    x = rng.uniform(0, 1, 120); y = .3 + .8 * x + rng.normal(0, .12, 120)
    ax2.scatter(x, y, s=26, c=x, cmap='YlGn', edgecolors='white', linewidths=.3, alpha=.95); ax2.plot([0, 1], [.3, 1.1], color='#F0AA6E', lw=2.2)
    for a in (ax, ax2):
        for sp in a.spines.values(): sp.set_visible(False)
        a.tick_params(colors=(.72, .84, .86), labelsize=8, length=0); a.grid(axis='y', color='white', alpha=.1)
    img_bg.alpha_composite(_png(fig))
    return img_bg


def code_card(width=318, lines=None, bg=(2, 33, 28, 232)):
    """Tarjeta con una linea de codigo con los colores clasicos de IDLE (versiones claras para fondo oscuro)."""
    lines = lines or [
        [('samples', '#E5E7EB'), (' = ', '#CBD5E1'), ('get_samples', '#C4B5FD'), ('()', '#CBD5E1')],
        [('au', '#E5E7EB'), (' = ', '#CBD5E1'), ('samples', '#E5E7EB'), ('.groupby(', '#CBD5E1'), ('"hole_id"', '#6EE7B7'), (')', '#CBD5E1')],
        [('        ["au_gpt"]', '#6EE7B7'), ('.mean()', '#CBD5E1')],
    ]
    f = F('consola.ttf', 15)
    h = 24 + 21 * len(lines) + 12
    im = Image.new('RGBA', (width, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, width - 1, h - 1], radius=14, fill=bg, outline=(255, 255, 255, 40), width=1)
    for i, c in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
        d.ellipse([14 + i * 16, 11, 14 + i * 16 + 9, 20], fill=c + (255,))
    y = 32
    for ln in lines:
        x = 16
        for text, col in ln:
            d.text((x, y), text, font=f, fill=col); x += d.textlength(text, font=f)
        y += 21
    return im


def build(theme_key, out, course_dir):
    t = THEMES[theme_key]
    img = gradient((W, H), t['top'], t['bottom']).convert('RGBA')
    # panel derecho un poco mas claro, con brillo
    panel_x = 760
    panel = gradient((W - panel_x, H), tuple(min(255, c + 6) for c in t['top']), tuple(min(255, c + 8) for c in t['bottom'])).convert('RGBA')
    img.alpha_composite(panel, (panel_x, 0))
    img = glow(img, (panel_x + 40, 60), 360, t['panel_glow'], .55)
    # borde suave entre paneles
    edge = Image.new('RGBA', (60, H), (0, 0, 0, 0)); ed = ImageDraw.Draw(edge)
    for i in range(60): ed.line([i, 0, i, H], fill=(0, 30, 26, int(70 * (1 - i / 60))))
    img.alpha_composite(edge, (panel_x, 0))

    # visual derecha
    pw, ph = 430, 540
    panel_img = {'geologia': lambda: geology_panel(course_dir, (pw, ph)), 'pbi': lambda: pbi_panel((pw, ph)), 'python': lambda: python_panel((pw, ph))}[theme_key]()
    mask = Image.new('L', (pw, ph), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=22, fill=255)
    frame = Image.new('RGBA', (pw, ph), (0, 38, 32, 150)); frame.alpha_composite(panel_img)
    img.paste(frame, (panel_x + 50, 50), mask)
    ImageDraw.Draw(img).rounded_rectangle([panel_x + 50, 50, panel_x + 50 + pw - 1, 50 + ph - 1], radius=22, outline=(255, 255, 255, 46), width=1)
    cards = {'geologia': None, 'python': [[('df', '#E5E7EB'), (' = ', '#CBD5E1'), ('pd.read_csv', '#C4B5FD'), ('(', '#CBD5E1'), ('"ensayes.csv"', '#6EE7B7'), (')', '#CBD5E1')],
                                          [('df', '#E5E7EB'), ('.groupby(', '#CBD5E1'), ('"pala"', '#6EE7B7'), (')', '#CBD5E1'), ('["tph"]', '#6EE7B7'), ('.mean()', '#CBD5E1')]],
             'pbi': [[('Ley Cu', '#FFD64F'), (' = ', '#CBD5E1'), ('DIVIDE', '#C4B5FD'), ('(', '#CBD5E1')],
                     [('    SUM', '#C4B5FD'), ('(Cu_fino), ', '#CBD5E1'), ('SUM', '#C4B5FD'), ('(Tonelaje))', '#CBD5E1')]]}
    cc = code_card(lines=cards[theme_key], bg={'geologia': (2, 33, 28, 232), 'pbi': (5, 18, 40, 236), 'python': (9, 22, 29, 236)}[theme_key])
    img.alpha_composite(cc, (panel_x + 50 - 34, 50 + ph - cc.height - 22))

    d = ImageDraw.Draw(img)
    # texto izquierdo
    x = 70
    for i, c in enumerate(t['dots']): d.ellipse([x + i * 34, 150, x + i * 34 + 23, 173], fill=c + (255,))
    ft = F('segoeuib.ttf', 92)
    d.text((x - 3, 196), t['title'][0], font=ft, fill=(255, 255, 255)); d.text((x - 3, 285), t['title'][1], font=ft, fill=(255, 255, 255))
    d.text((x, 402), t['subtitle'], font=F('segoeuil.ttf', 33), fill=t['accent2'])
    d.text((x, 453), t['tools'], font=F('segoeuib.ttf', 25), fill=t['accent'])
    d.line([x, 520, x + 360, 520], fill=t['accent'] + (150,), width=2)
    d.text((x, 540), 'Nilson R. Garrido Asenjo', font=F('segoeui.ttf', 27), fill=(240, 248, 245))
    d.text((x, 578), 'Mining Engineer  |  Data Analyst  |  Python Developer', font=F('segoeuil.ttf', 19), fill=t['accent'])
    img.convert('RGB').save(out, optimize=True)
    return out


if __name__ == '__main__':
    key, out = sys.argv[1], sys.argv[2]
    cd = sys.argv[3] if len(sys.argv) > 3 else os.environ.get('COURSE_DIR', '.')
    print(build(key, out, cd))

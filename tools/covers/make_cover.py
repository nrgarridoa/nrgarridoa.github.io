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

# Identidad de marca: el fondo, los puntos y los colores de texto son los mismos en todos los cursos.
# Solo cambian el titulo, las tecnologias y la visualizacion de la derecha (que debe representar el curso).
BRAND = dict(top=(0, 52, 45), bottom=(0, 74, 62), panel_glow=(0, 108, 90), accent=(125, 211, 175), accent2=(167, 243, 208),
             dots=((139, 195, 74), (255, 160, 0), (239, 83, 80)))
THEMES = {
    'geologia': dict(BRAND, title=['Python para', 'Geología'], subtitle='De los datos de sondaje al mapa de leyes',
                     tools='Pandas  ·  GeoPandas  ·  Matplotlib  ·  Kriging'),
    'pbi': dict(BRAND, title=['Power BI', 'para Minería'], subtitle='Del dato operativo al dashboard',
                tools='DAX  ·  Power Query  ·  Modelado  ·  Reportes'),
    'python': dict(BRAND, title=['Python para', 'Minería'], subtitle='Análisis de datos y modelos para operaciones',
                   tools='Pandas  ·  Matplotlib  ·  scikit-learn  ·  Plotly'),
}
GREEN, MINT, AMBER, RED = '#34D399', '#6EE7B7', '#FBBF24', '#F87171'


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


def _style_ax(ax, size=8):
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.patch.set_alpha(0)
    ax.tick_params(colors=(.76, .9, .86), labelsize=size, length=0)
    ax.grid(axis='y', color='white', alpha=.10, zorder=0)


def pbi_panel(size):
    """Tablero de operaciones de una mina: indicadores, produccion mensual contra meta y disponibilidad por flota."""
    w, h = size
    rng = np.random.default_rng(7)
    img = Image.new('RGBA', size, (2, 33, 28, 210)); d = ImageDraw.Draw(img)
    kpis = [('Producción', '1,86 Mt', '+4,2 %', True), ('Ley Cu', '0,68 %', '+0,03', True), ('Disponib.', '87,4 %', '-1,1 %', False)]
    kw = (w - 48) // 3
    for i, (lab, val, dl, up) in enumerate(kpis):
        x = 16 + i * (kw + 8)
        d.rounded_rectangle([x, 18, x + kw, 100], radius=12, fill=(255, 255, 255, 20), outline=(255, 255, 255, 40))
        d.text((x + 12, 26), lab, font=F('segoeui.ttf', 13), fill=(190, 230, 215))
        d.text((x + 12, 46), val, font=F('segoeuib.ttf', 24), fill=(255, 255, 255))
        d.text((x + 12, 78), dl, font=F('segoeuib.ttf', 13), fill=(110, 231, 183) if up else (248, 135, 120))
    d.text((18, 112), 'Producción mensual vs. meta (kt)', font=F('segoeui.ttf', 13), fill=(190, 230, 215))
    fig = _fig((w - 32, 108)); ax = fig.add_axes([.07, .17, .9, .74]); _style_ax(ax)
    m = np.arange(12); prod = 150 + 34 * np.sin(m / 2.0) + rng.normal(0, 6, 12); meta = 158
    ax.bar(m, prod, color=[AMBER if v >= meta else GREEN for v in prod], width=.62, zorder=3)
    ax.axhline(meta, color='white', lw=1.3, ls='--', alpha=.75, zorder=4)
    ax.set_xticks(m); ax.set_xticklabels(list('ENFMAMJJASON')); ax.set_yticks([0, 160])
    img.alpha_composite(_png(fig), (16, 130))
    d.text((18, 240), 'Plan de minado · tonelaje y flota de camiones', font=F('segoeui.ttf', 13), fill=(190, 230, 215))
    lx = 18
    for lab, col in (('Tons (Mt)', (52, 211, 153)), ('% Espera', (248, 113, 113)), ('% Cobertura pala', (251, 191, 36)), ('% Cola', (196, 181, 253))):
        d.rectangle([lx, 263, lx + 10, 273], fill=col); d.text((lx + 15, 259), lab, font=F('segoeui.ttf', 12), fill=(215, 240, 230))
        lx += 15 + int(d.textlength(lab, font=F('segoeui.ttf', 12))) + 14
    fig = _fig((w - 32, 148)); ax = fig.add_axes([.10, .20, .79, .74]); _style_ax(ax); ax.grid(False)
    x = np.arange(1, 51)
    tons = 4.45 / (1 + np.exp(-(x - 17) / 6.5)); tons = tons / tons[-1] * 4.45
    cob = np.clip(1 / (1 + np.exp(-(x - 14) / 7)) * 1.04 + 0.01 * (x < 10), 0, 1); cob = np.maximum.accumulate(cob)
    esp = np.clip(1 - 1 / (1 + np.exp(-(x - 18) / 6.0)) * 1.06, 0, .97)
    cola = np.clip((x - 10) / 40, 0, 1) * .41 * (x > 10)
    ax.bar(x, tons, width=.7, color=GREEN, alpha=.85, zorder=2); ax.set_ylim(0, 5); ax.set_yticks([0, 2.5, 5]); ax.set_yticklabels(['0', '2,5', '5'])
    ax.set_xticks([1, 10, 20, 30, 40, 50]); ax.set_xlabel('Camiones', color=(.76, .9, .86), fontsize=8, labelpad=2)
    ax2 = ax.twinx(); ax2.patch.set_alpha(0)
    for sp in ax2.spines.values(): sp.set_visible(False)
    ax2.plot(x, esp, color=RED, lw=2.4, zorder=5); ax2.plot(x, cob, color=AMBER, lw=2.4, zorder=5); ax2.plot(x, cola, color='#C4B5FD', lw=2.4, zorder=5)
    ax2.set_ylim(0, 1); ax2.set_yticks([0, .5, 1]); ax2.set_yticklabels(['0 %', '50 %', '100 %']); ax2.tick_params(colors=(.76, .9, .86), labelsize=8, length=0)
    img.alpha_composite(_png(fig), (16, 274))
    return img


def python_panel(size):
    """Analisis de datos de operacion: produccion por turno con media movil y anomalias, y ciclos por pala."""
    w, h = size
    rng = np.random.default_rng(11)
    img = Image.new('RGBA', size, (2, 33, 28, 210)); d = ImageDraw.Draw(img)
    d.text((18, 14), 'Tonelaje por turno (t) · media móvil y anomalías', font=F('segoeui.ttf', 13), fill=(190, 230, 215))
    fig = _fig((w - 32, 195)); ax = fig.add_axes([.08, .12, .89, .8]); _style_ax(ax)
    n = 90; t = np.arange(n); y = 4200 + 260 * np.sin(t / 7) + rng.normal(0, 170, n)
    ma = np.convolve(y, np.ones(7) / 7, mode='same'); ma[:3] = np.nan; ma[-3:] = np.nan
    out = np.abs(y - 4200 - 260 * np.sin(t / 7)) > 300
    ax.plot(t, y, color=MINT, lw=1.2, alpha=.55); ax.plot(t, ma, color=GREEN, lw=2.6, zorder=4)
    ax.scatter(t[out], y[out], s=34, color=AMBER, edgecolors='white', linewidths=.6, zorder=5)
    ax.set_xticks([]); ax.set_yticks([3800, 4200, 4600])
    img.alpha_composite(_png(fig), (16, 34))
    d.text((18, 244), 'Tiempo de ciclo por pala (min)', font=F('segoeui.ttf', 13), fill=(190, 230, 215))
    fig = _fig((w - 32, 178)); ax = fig.add_axes([.08, .16, .89, .78]); _style_ax(ax)
    data = [rng.normal(m, s, 60) for m, s in ((26, 3.2), (24, 2.6), (29, 4.5), (25, 3.0))]
    bp = ax.boxplot(data, patch_artist=True, widths=.5, medianprops=dict(color='white', lw=1.6), whiskerprops=dict(color=(1, 1, 1, .55)),
                    capprops=dict(color=(1, 1, 1, .55)), flierprops=dict(marker='o', markerfacecolor=AMBER, markeredgecolor='none', markersize=4))
    for box, col in zip(bp['boxes'], [GREEN, GREEN, AMBER, GREEN]): box.set(facecolor=col, alpha=.85, edgecolor='none')
    ax.set_xticklabels(['PL-01', 'PL-02', 'PL-03', 'PL-04']); ax.set_yticks([20, 30, 40])
    img.alpha_composite(_png(fig), (16, 260))
    return img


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


CARDS = {'geologia': None,
         'python': [[('turnos', '#E5E7EB'), (' = ', '#CBD5E1'), ('pd.read_csv', '#C4B5FD'), ('(', '#CBD5E1'), ('"turnos.csv"', '#6EE7B7'), (')', '#CBD5E1')],
                    [('turnos', '#E5E7EB'), ('.groupby(', '#CBD5E1'), ('"pala"', '#6EE7B7'), (').ciclo.mean()', '#CBD5E1')]],
         'pbi': [[('Ley Cu', '#FBBF24'), (' = ', '#CBD5E1'), ('DIVIDE', '#C4B5FD'), ('(', '#CBD5E1')],
                 [('    SUM', '#C4B5FD'), ('(Cu_fino), ', '#CBD5E1'), ('SUM', '#C4B5FD'), ('(Tonelaje))', '#CBD5E1')]]}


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
    cc = code_card(lines=CARDS[theme_key])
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


def art(theme_key, out, course_dir, size=(1400, 520)):
    """Version grafica sin texto (banner 'Continua donde lo dejaste' del aula): mismo fondo de marca y visual del curso."""
    t = THEMES[theme_key]; AW, AH = size
    img = gradient(size, t['top'], t['bottom']).convert('RGBA')
    pw, ph = 430, 540
    panel_img = {'geologia': lambda: geology_panel(course_dir, (pw, ph)), 'pbi': lambda: pbi_panel((pw, ph)), 'python': lambda: python_panel((pw, ph))}[theme_key]()
    mask = Image.new('L', (pw, ph), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=22, fill=255)
    frame = Image.new('RGBA', (pw, ph), (0, 38, 32, 150)); frame.alpha_composite(panel_img)
    box = Image.new('RGBA', (pw, ph), (0, 0, 0, 0)); box.paste(frame, (0, 0), mask)
    ImageDraw.Draw(box).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=22, outline=(255, 255, 255, 46), width=2)
    sc = (AH - 100) / ph; box = box.resize((int(pw * sc), int(ph * sc)), Image.LANCZOS)
    px = AW - box.width - 60
    img = glow(img, (px + box.width // 2, AH // 2), 420, t['panel_glow'], .6)
    img.alpha_composite(box, (px, 50))
    cc = code_card(lines=None if theme_key == 'geologia' else CARDS[theme_key])
    img.alpha_composite(cc, (px - cc.width + 60, AH - cc.height - 62))
    d = ImageDraw.Draw(img)
    for i, c in enumerate(t['dots']): d.ellipse([60 + i * 30, 44, 60 + i * 30 + 19, 63], fill=c + (255,))
    img.convert('RGB').save(out, optimize=True)
    return out


def hero(out, scale=1.35):
    """Visual del hero del sitio: tablero de operaciones mineras con tarjeta de codigo, fondo transparente."""
    pw, ph = 430, 462
    panel_img = pbi_panel((430, 540)).crop((0, 0, pw, ph))
    mask = Image.new('L', (pw, ph), 0); ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=22, fill=255)
    frame = Image.new('RGBA', (pw, ph), (0, 38, 32, 235)); frame.alpha_composite(panel_img)
    box = Image.new('RGBA', (pw, ph), (0, 0, 0, 0)); box.paste(frame, (0, 0), mask)
    ImageDraw.Draw(box).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=22, outline=(110, 231, 183, 90), width=2)
    box = box.resize((int(pw * scale), int(ph * scale)), Image.LANCZOS)
    cc = code_card(width=380, lines=[[('turnos', '#E5E7EB'), (' = ', '#CBD5E1'), ('pd.read_csv', '#C4B5FD'), ('(', '#CBD5E1'), ('"produccion.csv"', '#6EE7B7'), (')', '#CBD5E1')],
                          [('turnos', '#E5E7EB'), ('.groupby(', '#CBD5E1'), ('"pala"', '#6EE7B7'), (').tph.mean()', '#CBD5E1')]])
    cc = cc.resize((int(cc.width * 1.1), int(cc.height * 1.1)), Image.LANCZOS)
    W2, H2 = box.width + 70, box.height + cc.height // 2 + 20
    img = Image.new('RGBA', (W2, H2), (0, 0, 0, 0))
    img.alpha_composite(box, (70, 0)); img.alpha_composite(cc, (0, box.height - cc.height // 2 + 20))
    img.save(out, optimize=True)
    return out


if __name__ == '__main__':
    key, out = sys.argv[1], sys.argv[2]
    cd = sys.argv[3] if len(sys.argv) > 3 else os.environ.get('COURSE_DIR', '.')
    print((hero(out) if key == 'hero' else (art if os.environ.get('ART') else build)(key, out, cd)))

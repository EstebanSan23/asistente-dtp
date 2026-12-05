#!/usr/bin/env python3
"""Genera un dataset sintético de capturas de pantalla del dominio DTP (4 clases).

Uso:  python generar_dataset_dtp.py --salida dataset_dtp --n 100 --seed 42
"""
import argparse
import os
import random
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASES = ["pantalla_error_sap", "formulario_registro", "portal_clientes", "confirmacion_ticket"]
T = 224  # tamaño de imagen (entrada nativa de ResNet50)


def fuente(tam):
    try:
        return ImageFont.load_default(size=tam)      # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def escribir(d, xy, texto, color, tam):
    try:
        d.text(xy, texto, fill=color, font=fuente(tam))
    except Exception:
        pass


def jit(color, d=20):
    """Variación aleatoria del color para que no todas las imágenes sean idénticas."""
    return tuple(max(0, min(255, v + random.randint(-d, d))) for v in color)


def lineas_texto(d, x, y, ancho, n, color, alto=6, sep=14):
    """Dibuja barras que simulan líneas de texto."""
    for i in range(n):
        w = int(ancho * random.uniform(0.5, 1.0))
        d.rounded_rectangle([x, y + i * sep, x + w, y + i * sep + alto], radius=2, fill=color)


def img_error_sap():
    img = Image.new("RGB", (T, T), jit((222, 226, 232)))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, T, 26], fill=jit((10, 50, 110)))
    escribir(d, (8, 5), "SAP", (255, 255, 255), 16)
    d.rectangle([0, 26, T, 48], fill=jit((200, 206, 216)))
    for i in range(random.randint(4, 7)):
        d.rectangle([8 + i * 28, 32, 26 + i * 28, 44], fill=jit((150, 158, 170)))
    lineas_texto(d, 12, 60, 190, 8, jit((170, 175, 185)))
    w, h = random.randint(120, 150), random.randint(80, 100)
    x0, y0 = random.randint(20, T - w - 20), random.randint(60, T - h - 20)
    d.rectangle([x0, y0, x0 + w, y0 + h], fill=(250, 250, 250), outline=(90, 90, 90), width=2)
    d.rectangle([x0, y0, x0 + w, y0 + 18], fill=jit((190, 20, 20)))
    escribir(d, (x0 + 6, y0 + 2), "Error", (255, 255, 255), 13)
    cx, cy = x0 + 22, y0 + 42
    d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=jit((200, 30, 30)))
    d.line([cx - 6, cy - 6, cx + 6, cy + 6], fill=(255, 255, 255), width=3)
    d.line([cx - 6, cy + 6, cx + 6, cy - 6], fill=(255, 255, 255), width=3)
    lineas_texto(d, x0 + 42, y0 + 30, w - 52, 3, jit((120, 120, 120)))
    d.rectangle([x0 + w // 2 - 18, y0 + h - 22, x0 + w // 2 + 18, y0 + h - 8],
                fill=jit((210, 210, 210)), outline=(100, 100, 100))
    escribir(d, (x0 + w // 2 - 8, y0 + h - 21), "OK", (0, 0, 0), 11)
    return img


def img_formulario():
    img = Image.new("RGB", (T, T), jit((250, 250, 250), 5))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, T, 30], fill=jit((40, 90, 170)))
    escribir(d, (10, 7), "Registro", (255, 255, 255), 15)
    n = random.randint(4, 6)
    paso = (T - 42 - 50) // n
    alto_caja = max(10, paso - 14)
    y = 42
    for _ in range(n):
        d.rounded_rectangle([14, y, 14 + random.randint(50, 90), y + 6], radius=2, fill=jit((70, 70, 70)))
        d.rectangle([14, y + 10, T - 14, y + 10 + alto_caja], fill=(255, 255, 255), outline=jit((150, 150, 150)))
        if random.random() < 0.5:
            d.rounded_rectangle([20, y + 14, 20 + random.randint(30, 110), y + 18], radius=2, fill=jit((120, 120, 120)))
        y += paso
    d.rounded_rectangle([T - 14 - 70, T - 38, T - 14, T - 14], radius=4,
                        fill=jit(random.choice([(40, 160, 80), (40, 90, 170)])))
    escribir(d, (T - 14 - 58, T - 34), "Enviar", (255, 255, 255), 12)
    return img


def img_portal():
    img = Image.new("RGB", (T, T), jit((238, 241, 245), 5))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, T, 30], fill=jit((0, 128, 128)))
    escribir(d, (10, 7), "Portal", (255, 255, 255), 15)
    d.ellipse([T - 26, 6, T - 10, 22], fill=(255, 255, 255))
    d.rectangle([0, 30, 48, T], fill=jit((35, 45, 60)))
    for i in range(random.randint(4, 6)):
        d.rounded_rectangle([8, 44 + i * 26, 40, 52 + i * 26], radius=3, fill=jit((110, 125, 145)))
    cols, filas, margen = random.choice([2, 3]), 2, 8
    cw = (T - 56 - margen - (cols - 1) * margen) // cols
    ch = 70
    for r in range(filas):
        for c in range(cols):
            x0, y0 = 56 + c * (cw + margen), 42 + r * (ch + margen)
            d.rectangle([x0, y0, x0 + cw, y0 + ch], fill=(255, 255, 255), outline=(200, 205, 212))
            d.rectangle([x0, y0, x0 + cw, y0 + 10],
                        fill=jit(random.choice([(0, 128, 128), (230, 150, 30), (70, 120, 200)])))
            for b in range(4):
                hb = random.randint(8, 40)
                bx = x0 + 8 + b * (cw // 5)
                d.rectangle([bx, y0 + ch - 4 - hb, bx + 8, y0 + ch - 4], fill=jit((120, 170, 200)))
    return img


def img_ticket():
    img = Image.new("RGB", (T, T), jit((235, 247, 238), 6))
    d = ImageDraw.Draw(img)
    cx, cy, r = T // 2 + random.randint(-10, 10), random.randint(60, 80), random.randint(34, 44)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=jit((40, 170, 80)))
    d.line([(cx - r // 2, cy), (cx - r // 6, cy + r // 3), (cx + r // 2, cy - r // 3)],
           fill=(255, 255, 255), width=6, joint="curve")
    escribir(d, (T // 2 - 50, cy + r + 8), "Ticket creado", jit((30, 110, 60)), 16)
    d.rounded_rectangle([30, 150, T - 30, 190], radius=8, fill=(255, 255, 255), outline=jit((40, 170, 80)), width=2)
    escribir(d, (46, 160), "TKT-%05d" % random.randint(0, 99999), (30, 30, 30), 18)
    lineas_texto(d, 46, 196, T - 100, 2, jit((150, 170, 155)), alto=5, sep=11)
    return img


GENERADORES = {
    "pantalla_error_sap": img_error_sap,
    "formulario_registro": img_formulario,
    "portal_clientes": img_portal,
    "confirmacion_ticket": img_ticket,
}


def agregar_ruido(img):
    """Ruido gaussiano + cambio de brillo para simular diferencias de captura."""
    arr = np.array(img).astype(np.float32)
    arr = arr * random.uniform(0.9, 1.1) + np.random.normal(0, random.uniform(2, 8), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def generar_dataset(salida="dataset_dtp", n=100, seed=42):
    """Genera n imágenes por clase y las divide en train/val/test (70/15/15 %). Importable desde otros scripts."""
    random.seed(seed)
    np.random.seed(seed)
    if os.path.exists(salida):
        shutil.rmtree(salida)

    n_train, n_val = int(n * 0.70), int(n * 0.15)
    for clase in CLASES:
        for i in range(n):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            carpeta = os.path.join(salida, split, clase)
            os.makedirs(carpeta, exist_ok=True)
            agregar_ruido(GENERADORES[clase]()).save(os.path.join(carpeta, f"{clase}_{i:03d}.png"))
    for split in ["train", "val", "test"]:
        total = sum(len(f) for _, _, f in os.walk(os.path.join(salida, split)))
        print(f"{split:5s}: {total} imágenes")
    print("Dataset generado en:", os.path.abspath(salida))
    return os.path.abspath(salida)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default="dataset_dtp")
    ap.add_argument("--n", type=int, default=100, help="imágenes por clase")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    generar_dataset(args.salida, args.n, args.seed)


if __name__ == "__main__":
    main()

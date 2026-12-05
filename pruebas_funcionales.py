#!/usr/bin/env python3
"""
pruebas_funcionales.py
======================
Pruebas funcionales de punta a punta contra la API desplegada (local o por Cloudflare Tunnel).
Genera evidencias para el documento técnico: resultados_pruebas.csv y resultados_pruebas.md

Uso:
    python pruebas_funcionales.py --url https://xxxx.trycloudflare.com
    python pruebas_funcionales.py                    # http://localhost:5000
"""
from __future__ import annotations

import argparse
import base64
import csv
import json
import time
from pathlib import Path

import requests

EJEMPLOS = Path(__file__).parent / "frontend" / "ejemplos"


def img(clase: str) -> bytes:
    return (EJEMPLOS / f"{clase}_1.png").read_bytes()


# (id, descripción, texto, clase_imagen | None, esperado{campo: valor}, encadenar_estado)
CASOS = [
    ("F01", "Saludo solo texto", "Hola, es mi primer día", None, {"intencion": "saludo", "accion_agente": "responder_guia"}, True),
    ("F02", "Consulta de paso", "¿Qué hago en el paso 2?", None, {"intencion": "consultar_paso", "accion_agente": "responder_guia"}, True),
    ("F03", "Memoria multi-turno", "¿y después qué sigue?", None, {"intencion": "consultar_paso"}, True),
    ("F04", "Paso + captura coherente", "¿Qué hago en el paso 1 de este formulario?", "formulario_registro",
     {"clase_imagen": "formulario_registro", "accion_agente": "responder_guia"}, True),
    ("F05", "Incoherencia paso↔pantalla", "Explícame el paso 3", "formulario_registro",
     {"accion_agente": "pedir_aclaracion"}, True),
    ("F06", "Error crítico (texto + SAP)", "Me sale un error en SAP que no está en el manual", "pantalla_error_sap",
     {"intencion": "escalar_duda", "accion_agente": "escalar_ti"}, True),
    ("F07", "Herramienta + portal", "¿Qué sistema uso para enviar el caso?", "portal_clientes",
     {"intencion": "solicitar_herramienta_sistema", "clase_imagen": "portal_clientes"}, True),
    ("F08", "Fallback 1/2", "¿Cuál es la capital de Francia?", None, {"intencion": "desconocida", "accion_agente": "pedir_aclaracion"}, True),
    ("F09", "Fallback 2/2 → escalamiento", "Recomiéndame una película", None,
     {"intencion": "desconocida", "accion_agente": "escalar_supervisor"}, True),
    ("F10", "Ortografía informal", "q hago en el pasoo 2 del dtp", None, {"intencion": "consultar_paso"}, True),
    ("F11", "Error crítico por palabras clave", "El sistema se congeló y perdí mi información", None,
     {"accion_agente": "escalar_ti"}, True),
    ("F12", "Despedida + ticket", "Muchas gracias, hasta luego", "confirmacion_ticket",
     {"intencion": "despedida", "accion_agente": "cerrar_conversacion"}, True),
]

CASOS_ERROR = [
    ("E01", "Texto vacío", {"json": {"texto": "   "}}, 400),
    ("E02", "Base64 inválido", {"json": {"texto": "hola", "imagen_base64": "@@no-base64@@"}}, 400),
    ("E03", "Archivo que no es imagen", {"files": {"imagen": ("falso.png", b"no soy una imagen", "image/png")},
                                        "data": {"texto": "hola"}}, 400),
    ("E04", "Estado con tipo inválido", {"json": {"texto": "hola", "estado": [1, 2]}}, 400),
    ("E05", "Content-Type no soportado", {"data": "texto plano", "headers": {"Content-Type": "text/plain"}}, 400),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:5000")
    ap.add_argument("--salida", default="resultados_pruebas")
    args = ap.parse_args()
    base = args.url.rstrip("/")

    salud = requests.get(f"{base}/health", timeout=15)
    print("GET /health →", salud.status_code, json.dumps(salud.json(), ensure_ascii=False)[:200])

    filas, estado = [], None
    for cid, desc, texto, clase, esperado, encadenar in CASOS:
        cuerpo = {"texto": texto, "estado": estado}
        if clase:
            cuerpo["imagen_base64"] = base64.b64encode(img(clase)).decode()
        t0 = time.perf_counter()
        r = requests.post(f"{base}/asistente", json=cuerpo, timeout=120)
        ms = round((time.perf_counter() - t0) * 1000)
        j = r.json()
        if encadenar and r.ok:
            estado = j["estado_actualizado"]
        fallas = [f"{k}={j.get(k)} (esperado {v})" for k, v in esperado.items() if j.get(k) != v]
        filas.append({
            "id": cid, "descripcion": desc, "texto": texto, "imagen": clase or "—", "http": r.status_code,
            "intencion": j.get("intencion"), "conf_texto": j.get("confianza_texto"),
            "clase_imagen": j.get("clase_imagen") or "—", "conf_imagen": j.get("confianza_imagen"),
            "accion_agente": j.get("accion_agente"), "regla": (j.get("detalle") or {}).get("regla_aplicada"),
            "latencia_ms": ms, "resultado": "PASA" if (r.ok and not fallas) else "FALLA", "observacion": "; ".join(fallas),
        })
        print(f"{cid} {filas[-1]['resultado']:5} {desc:32} → {j.get('intencion')} | {j.get('accion_agente')} | {ms} ms")

    for cid, desc, kwargs, esperado_http in CASOS_ERROR:
        r = requests.post(f"{base}/asistente", timeout=30, **kwargs)
        try:
            msg = r.json().get("error", {}).get("mensaje")
        except ValueError:
            msg = r.text[:80]
        ok = r.status_code == esperado_http
        filas.append({"id": cid, "descripcion": desc, "texto": "—", "imagen": "—", "http": r.status_code,
                      "intencion": "—", "conf_texto": None, "clase_imagen": "—", "conf_imagen": None,
                      "accion_agente": "—", "regla": "—", "latencia_ms": None,
                      "resultado": "PASA" if ok else "FALLA", "observacion": msg})
        print(f"{cid} {filas[-1]['resultado']:5} {desc:32} → HTTP {r.status_code}: {msg}")

    with open(f"{args.salida}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    cols = ["id", "descripcion", "imagen", "http", "intencion", "conf_texto", "clase_imagen", "conf_imagen",
            "accion_agente", "latencia_ms", "resultado"]
    with open(f"{args.salida}.md", "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for fila in filas:
            f.write("| " + " | ".join("" if fila[c] is None else str(fila[c]) for c in cols) + " |\n")

    metr = requests.get(f"{base}/metricas", timeout=15).json()
    pasan = sum(fila["resultado"] == "PASA" for fila in filas)
    print(f"\nResultado: {pasan}/{len(filas)} pruebas pasan")
    print("GET /metricas →", json.dumps(metr, ensure_ascii=False))
    print(f"Evidencias: {args.salida}.csv y {args.salida}.md")


if __name__ == "__main__":
    main()

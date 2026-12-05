#!/usr/bin/env python3
"""
api_flask.py
============
API REST de inferencia del Asistente Multimodal de DTPs.

Endpoints
---------
GET  /            Información básica y lista de endpoints.
GET  /health      Estado de la API y de los modelos cargados (monitoreo).
GET  /metricas    Contadores de uso: peticiones, errores, latencia promedio, acciones del agente.
POST /asistente   Procesa un turno de conversación (texto + imagen opcional + estado).

Formatos aceptados en POST /asistente
-------------------------------------
1) application/json
   {"texto": "...", "imagen_base64": "<base64 o data URL>", "estado": {...}, "historial": [...]}
2) multipart/form-data
   campos: texto, estado (JSON en texto), historial (JSON en texto); archivo: imagen

Ejecución:  python api_flask.py            (puerto 5000; variables: PORT, DIR_MODELOS, SOLO_TEXTO=1)
"""
from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import os
import platform
import threading
import time
import traceback
import uuid
from collections import Counter
from datetime import datetime, timezone

from flask import Flask, g, jsonify, request
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import HTTPException

from agente_dtp import AgenteAsistenteDTP

# ---------------------------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------------------------
DIR_BASE = os.path.dirname(os.path.abspath(__file__))
DIR_MODELOS = os.environ.get("DIR_MODELOS", os.path.join(DIR_BASE, "modelos"))
SOLO_TEXTO = os.environ.get("SOLO_TEXTO", "0") == "1"
MAX_LARGO_TEXTO = 1000
MAX_BYTES_IMAGEN = 5 * 1024 * 1024
FORMATOS_IMAGEN = {"PNG", "JPEG", "WEBP", "BMP"}
VERSION_API = "1.0.0"

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
                    handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(DIR_BASE, "api_dtp.log"), encoding="utf-8")])
log = logging.getLogger("api_dtp")


class ErrorValidacion(Exception):
    """Error de entrada del cliente → HTTP 400."""

    def __init__(self, mensaje, campo=None):
        super().__init__(mensaje)
        self.mensaje, self.campo = mensaje, campo


# ---------------------------------------------------------------------------------------------
# Monitoreo básico (en memoria)
# ---------------------------------------------------------------------------------------------
class Monitor:
    def __init__(self):
        self._lock = threading.Lock()
        self.inicio = time.time()
        self.peticiones = 0
        self.errores_4xx = 0
        self.errores_5xx = 0
        self.latencias_ms = []
        self.acciones = Counter()
        self.intenciones = Counter()
        self.con_imagen = 0

    def registrar(self, status, latencia_ms, resultado=None, con_imagen=False):
        with self._lock:
            self.peticiones += 1
            self.errores_4xx += 400 <= status < 500
            self.errores_5xx += status >= 500
            self.latencias_ms = (self.latencias_ms + [latencia_ms])[-500:]
            self.con_imagen += con_imagen
            if resultado:
                self.acciones[resultado["accion_agente"]] += 1
                self.intenciones[resultado["intencion"]] += 1

    def resumen(self):
        with self._lock:
            lat = self.latencias_ms
            return {
                "uptime_s": round(time.time() - self.inicio, 1),
                "peticiones_asistente": self.peticiones,
                "peticiones_con_imagen": self.con_imagen,
                "errores_4xx": self.errores_4xx,
                "errores_5xx": self.errores_5xx,
                "latencia_promedio_ms": round(sum(lat) / len(lat), 1) if lat else None,
                "latencia_max_ms": max(lat) if lat else None,
                "acciones_agente": dict(self.acciones),
                "intenciones": dict(self.intenciones),
            }


# ---------------------------------------------------------------------------------------------
# Validación de entradas
# ---------------------------------------------------------------------------------------------
def _validar_texto(texto):
    if texto is None:
        raise ErrorValidacion("El campo 'texto' es obligatorio.", "texto")
    if not isinstance(texto, str):
        raise ErrorValidacion("El campo 'texto' debe ser una cadena.", "texto")
    texto = texto.strip()
    if not texto:
        raise ErrorValidacion("El campo 'texto' no puede estar vacío.", "texto")
    if len(texto) > MAX_LARGO_TEXTO:
        raise ErrorValidacion(f"El texto excede {MAX_LARGO_TEXTO} caracteres.", "texto")
    return texto


def _validar_bytes_imagen(datos: bytes) -> Image.Image:
    if not datos:
        raise ErrorValidacion("La imagen está vacía.", "imagen")
    if len(datos) > MAX_BYTES_IMAGEN:
        raise ErrorValidacion(f"La imagen excede {MAX_BYTES_IMAGEN // (1024 * 1024)} MB.", "imagen")
    try:
        img = Image.open(io.BytesIO(datos))
        img.verify()                                  # detecta archivos corruptos o que no son imagen
        img = Image.open(io.BytesIO(datos))           # verify() invalida el objeto; se vuelve a abrir
        formato = img.format
        img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as e:
        raise ErrorValidacion(f"El archivo no es una imagen válida ({type(e).__name__}).", "imagen") from e
    if formato not in FORMATOS_IMAGEN:
        raise ErrorValidacion(f"Formato {formato} no permitido. Usa: {', '.join(sorted(FORMATOS_IMAGEN))}.", "imagen")
    if min(img.size) < 32:
        raise ErrorValidacion("La imagen es demasiado pequeña (mínimo 32×32 px).", "imagen")
    return img


def _decodificar_base64(cadena):
    if not isinstance(cadena, str):
        raise ErrorValidacion("'imagen_base64' debe ser una cadena.", "imagen_base64")
    if cadena.startswith("data:"):                    # data URL: data:image/png;base64,....
        cadena = cadena.split(",", 1)[-1]
    try:
        return base64.b64decode(cadena, validate=True)
    except (binascii.Error, ValueError) as e:
        raise ErrorValidacion("'imagen_base64' no es base64 válido.", "imagen_base64") from e


def _parsear_json_campo(valor, nombre, tipo):
    if valor in (None, ""):
        return None
    if isinstance(valor, str):
        try:
            valor = json.loads(valor)
        except json.JSONDecodeError as e:
            raise ErrorValidacion(f"'{nombre}' no es JSON válido.", nombre) from e
    if valor is not None and not isinstance(valor, tipo):
        raise ErrorValidacion(f"'{nombre}' debe ser de tipo {tipo.__name__}.", nombre)
    return valor


def extraer_entrada():
    """Devuelve (texto, imagen PIL | None, estado, historial) a partir de JSON o multipart/form-data."""
    if request.is_json:
        cuerpo = request.get_json(silent=True)
        if not isinstance(cuerpo, dict):
            raise ErrorValidacion("El cuerpo JSON es inválido o no es un objeto.")
        texto = _validar_texto(cuerpo.get("texto"))
        b64 = cuerpo.get("imagen_base64")
        imagen = _validar_bytes_imagen(_decodificar_base64(b64)) if b64 else None
        estado = _parsear_json_campo(cuerpo.get("estado"), "estado", dict)
        historial = _parsear_json_campo(cuerpo.get("historial"), "historial", list)
    elif request.mimetype in ("multipart/form-data", "application/x-www-form-urlencoded"):
        texto = _validar_texto(request.form.get("texto"))
        imagen = None
        archivo = request.files.get("imagen")
        if archivo is not None and archivo.filename:
            imagen = _validar_bytes_imagen(archivo.read())
        elif request.form.get("imagen_base64"):
            imagen = _validar_bytes_imagen(_decodificar_base64(request.form["imagen_base64"]))
        estado = _parsear_json_campo(request.form.get("estado"), "estado", dict)
        historial = _parsear_json_campo(request.form.get("historial"), "historial", list)
    else:
        raise ErrorValidacion("Content-Type no soportado. Usa application/json o multipart/form-data.")
    return texto, imagen, estado, historial


# ---------------------------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------------------------
def crear_app(agente: AgenteAsistenteDTP | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES_IMAGEN * 2  # base64 ocupa ~33 % más
    app.json.ensure_ascii = False
    app.json.sort_keys = False

    monitor = Monitor()
    error_carga = None

    # Los modelos se cargan UNA sola vez, al crear la app (no en cada petición)
    if agente is None:
        try:
            t0 = time.time()
            agente = AgenteAsistenteDTP.desde_directorio(DIR_MODELOS, cargar_imagen=not SOLO_TEXTO)
            agente.calentar()
            log.info("Modelos cargados en %.1f s (visual: %s)", time.time() - t0, agente.imagen_disponible)
        except Exception as e:  # la API arranca igual para poder reportar el problema en /health
            error_carga = f"{type(e).__name__}: {e}"
            log.exception("No se pudieron cargar los modelos")
    app.config["AGENTE"] = agente

    def respuesta_error(status, codigo, mensaje, **extra):
        cuerpo = {"ok": False, "error": {"codigo": codigo, "mensaje": mensaje, **extra},
                  "request_id": getattr(g, "request_id", None)}
        return jsonify(cuerpo), status

    @app.before_request
    def _antes():
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        g.t0 = time.perf_counter()

    @app.after_request
    def _despues(resp):
        resp.headers["X-Request-ID"] = g.get("request_id", "")
        resp.headers["X-Tiempo-ms"] = f"{(time.perf_counter() - g.get('t0', time.perf_counter())) * 1000:.1f}"
        return resp

    # ------------------------------ Endpoints ------------------------------
    @app.get("/")
    def raiz():
        return jsonify({"servicio": "API Asistente Multimodal DTP", "version": VERSION_API,
                        "endpoints": {"GET /health": "estado", "GET /metricas": "monitoreo",
                                      "POST /asistente": "inferencia (JSON o multipart/form-data)"}})

    @app.get("/health")
    def health():
        ag = app.config["AGENTE"]
        listo = ag is not None
        cuerpo = {
            "ok": listo,
            "estado": "ok" if listo and ag.imagen_disponible else ("degradado" if listo else "error"),
            "version": VERSION_API,
            "hora_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "modelos": {
                "texto": listo,
                "imagen": bool(listo and ag.imagen_disponible),
                "clases_imagen": ag.clases_imagen if listo else [],
                "umbral_texto": ag.umbral_texto if listo else None,
                "umbral_imagen": ag.umbral_imagen if listo else None,
                "fecha_entrenamiento": ag.metadatos.get("fecha_entrenamiento") if listo else None,
            },
            "python": platform.python_version(),
            "error_carga": error_carga,
        }
        return jsonify(cuerpo), (200 if listo else 503)

    @app.get("/metricas")
    def metricas():
        return jsonify({"ok": True, **monitor.resumen()})

    @app.post("/asistente")
    def asistente():
        t0 = time.perf_counter()
        con_imagen = False
        ag = app.config["AGENTE"]
        try:
            if ag is None:
                monitor.registrar(503, 0)
                return respuesta_error(503, "modelos_no_cargados",
                                       "Los modelos no están cargados. Revisa /health y ejecuta entrenar_y_guardar.py.")
            texto, imagen, estado, historial = extraer_entrada()
            con_imagen = imagen is not None
            resultado = ag.procesar(texto, imagen=imagen, estado=estado, historial=historial)
            latencia = round((time.perf_counter() - t0) * 1000, 1)
            monitor.registrar(200, latencia, resultado, con_imagen)
            return jsonify({"ok": True, "request_id": g.request_id, "latencia_ms": latencia, **resultado}), 200
        except ErrorValidacion as e:
            monitor.registrar(400, round((time.perf_counter() - t0) * 1000, 1), con_imagen=con_imagen)
            log.warning("[%s] 400 %s", g.request_id, e.mensaje)
            return respuesta_error(400, "entrada_invalida", e.mensaje, campo=e.campo)
        except Exception as e:  # error inesperado: se registra el detalle, al cliente se le da un mensaje controlado
            monitor.registrar(500, round((time.perf_counter() - t0) * 1000, 1), con_imagen=con_imagen)
            log.error("[%s] 500 %s\n%s", g.request_id, e, traceback.format_exc())
            return respuesta_error(500, "error_interno", "Ocurrió un error interno al procesar la solicitud.",
                                   tipo=type(e).__name__)

    # ------------------------------ Manejadores globales ------------------------------
    @app.errorhandler(413)
    def demasiado_grande(_):
        return respuesta_error(413, "carga_demasiado_grande",
                               f"La petición excede el límite de {app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)} MB.")

    @app.errorhandler(HTTPException)
    def http_error(e):
        return respuesta_error(e.code, e.name.lower().replace(" ", "_"), e.description)

    @app.errorhandler(Exception)
    def error_no_controlado(e):
        log.exception("Error no controlado")
        return respuesta_error(500, "error_interno", "Error interno del servidor.")

    return app


if __name__ == "__main__":
    # Para producción también puede usarse: gunicorn -w 1 -b 0.0.0.0:5000 "api_flask:crear_app()"
    app = crear_app()
    puerto = int(os.environ.get("PORT", 5000))
    log.info("API escuchando en http://0.0.0.0:%s", puerto)
    # threaded=True: atiende /health mientras otra petición está en inferencia
    app.run(host="0.0.0.0", port=puerto, debug=False, threaded=True)

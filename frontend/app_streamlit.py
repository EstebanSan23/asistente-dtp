"""
app_streamlit.py
================
Interfaz web (Streamlit) del Asistente Multimodal de DTPs.

La app NO carga modelos: consume la API REST de Flask (expuesta con Cloudflare Tunnel).
URL de la API, en orden de prioridad:
    1. Campo de la barra lateral (editable en vivo)
    2. st.secrets["API_URL"]   (Streamlit Community Cloud → Settings → Secrets)
    3. Variable de entorno API_URL
    4. http://localhost:5000
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

# ---------------------------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------------------------
st.set_page_config(page_title="Asistente DTP · New Hires", page_icon="🤖", layout="wide")

DIR_EJEMPLOS = Path(__file__).parent / "ejemplos"
MAX_MB = 5
TIMEOUT = (6, 90)          # (conexión, lectura) en segundos; la 1.ª inferencia con ResNet50 puede tardar
FORMATOS = ["png", "jpg", "jpeg", "webp", "bmp"]

ACCIONES_UI = {
    "responder_guia": ("✅", "Responder con guía del DTP"),
    "pedir_aclaracion": ("❓", "Pedir aclaración"),
    "escalar_ti": ("🚨", "Escalamiento automático a TI"),
    "escalar_supervisor": ("🧑‍💼", "Escalamiento a supervisor"),
    "cerrar_conversacion": ("👋", "Cerrar conversación"),
}
NIVEL_UI = {"critico": st.error, "advertencia": st.warning, "info": st.info}

EJEMPLOS_PREGUNTAS = [
    "Hola, es mi primer día de entrenamiento",
    "¿Qué hago en el paso 2 del DTP?",
    "¿Qué sistema uso para la validación?",
    "Me sale un error en SAP que no está en el manual",
    "El sistema se congeló y perdí mi información",
    "Gracias, eso es todo",
]


def url_por_defecto() -> str:
    try:
        valor = st.secrets.get("API_URL")
    except Exception:          # no existe secrets.toml (ejecución local)
        valor = None
    return (valor or os.environ.get("API_URL") or "http://localhost:5000").rstrip("/")


def inicializar_estado():
    ss = st.session_state
    ss.setdefault("mensajes", [])            # [{rol, contenido, imagen(bytes)|None, meta(dict)|None}]
    ss.setdefault("estado_agente", None)     # estado conversacional devuelto por la API
    ss.setdefault("ultimo", None)            # último resultado completo de la API
    ss.setdefault("uploader_key", 0)         # cambiar la key vacía el file_uploader tras enviar
    ss.setdefault("pendiente", None)         # pregunta de ejemplo pulsada en la barra lateral
    ss.setdefault("salud", None)
    ss.setdefault("api_url", url_por_defecto())


# ---------------------------------------------------------------------------------------------
# Comunicación con la API (todas las fallas se convierten en mensajes amigables)
# ---------------------------------------------------------------------------------------------
def _mensaje_http(resp: requests.Response) -> str:
    try:
        err = resp.json().get("error", {})
        return err.get("mensaje") or f"Error HTTP {resp.status_code}"
    except ValueError:
        if resp.status_code in (502, 503, 504, 530, 1033):
            return (f"El backend no está disponible (HTTP {resp.status_code}). Es probable que la sesión de Colab o "
                    "el túnel de Cloudflare se hayan detenido: vuelve a ejecutarlos y actualiza la URL.")
        return f"Respuesta inesperada del servidor (HTTP {resp.status_code})."


def llamar_api(metodo: str, ruta: str, **kwargs) -> tuple[bool, dict | str]:
    url = st.session_state.api_url.rstrip("/") + ruta
    try:
        resp = requests.request(metodo, url, timeout=kwargs.pop("timeout", TIMEOUT), **kwargs)
    except requests.exceptions.Timeout:
        return False, "⏱️ La API tardó demasiado en responder. Intenta de nuevo en unos segundos."
    except requests.exceptions.SSLError:
        return False, "🔒 Error de certificado SSL al conectar con la API. Revisa que la URL empiece con https://."
    except requests.exceptions.ConnectionError:
        return False, ("🔌 No se pudo conectar con la API. Verifica que Flask y el túnel de Cloudflare estén activos "
                       "y que la URL de la barra lateral sea correcta.")
    except requests.exceptions.RequestException as e:
        return False, f"No se pudo completar la solicitud ({type(e).__name__})."
    if not resp.ok:
        return False, _mensaje_http(resp)
    try:
        return True, resp.json()
    except ValueError:
        return False, "La API respondió con un formato inesperado (no es JSON)."


def verificar_salud():
    ok, datos = llamar_api("GET", "/health", timeout=(5, 10))
    st.session_state.salud = {"ok": ok, "datos": datos}


def validar_imagen(datos: bytes) -> str | None:
    """Validación del lado del cliente antes de enviar. Devuelve un mensaje de error o None."""
    if len(datos) > MAX_MB * 1024 * 1024:
        return f"La imagen pesa más de {MAX_MB} MB."
    try:
        Image.open(io.BytesIO(datos)).verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        return "El archivo seleccionado no es una imagen válida."
    return None


def enviar_turno(texto: str, imagen: tuple[str, bytes] | None):
    ss = st.session_state
    historial = [{"rol": m["rol"], "contenido": m["contenido"][:300]} for m in ss.mensajes[-10:]]
    data = {"texto": texto, "historial": json.dumps(historial, ensure_ascii=False)}
    if ss.estado_agente:
        data["estado"] = json.dumps(ss.estado_agente, ensure_ascii=False)
    files = None
    if imagen:
        nombre, contenido = imagen
        ext = nombre.rsplit(".", 1)[-1].lower()
        files = {"imagen": (nombre, contenido, f"image/{'jpeg' if ext == 'jpg' else ext}")}
    return llamar_api("POST", "/asistente", data=data, files=files)


# ---------------------------------------------------------------------------------------------
# Componentes visuales
# ---------------------------------------------------------------------------------------------
def barra_confianza(etiqueta: str, valor: float | None, umbral: float | None = None):
    if valor is None:
        st.caption(f"{etiqueta}: —")
        return
    marca = "" if umbral is None else (" ✅" if valor >= umbral else f" ⚠️ (< umbral {umbral:.0%})")
    st.progress(min(max(float(valor), 0.0), 1.0), text=f"{etiqueta}: {valor:.0%}{marca}")


def panel_analisis(r: dict, compacto: bool = False):
    """Explica al usuario qué entendió el sistema y qué decidió el agente."""
    umbrales = (st.session_state.salud or {}).get("datos") or {}
    umbrales = umbrales.get("modelos", {}) if isinstance(umbrales, dict) else {}
    icono, accion = ACCIONES_UI.get(r["accion_agente"], ("⚙️", r["accion_agente"]))

    st.markdown(f"**Decisión del agente:** {icono} {accion}")
    st.markdown(f"**Intención detectada:** `{r['intencion']}`")
    barra_confianza("Confianza texto", r["confianza_texto"], umbrales.get("umbral_texto"))
    if r.get("clase_imagen"):
        st.markdown(f"**Pantalla detectada:** `{r['clase_imagen']}`")
        barra_confianza("Confianza imagen", r["confianza_imagen"], umbrales.get("umbral_imagen"))
    ents = r.get("entidades") or {}
    st.markdown("**Entidades:** " + (" · ".join(f"{k}: `{', '.join(v)}`" for k, v in ents.items()) or "ninguna"))
    det = r.get("detalle", {})
    if det.get("coherencia", {}).get("resultado") not in (None, "sin_imagen_confiable"):
        st.markdown(f"**Coherencia texto↔imagen:** {det['coherencia']['resultado']}")
    if compacto:
        return
    for nota in r.get("notas_de_alerta", []):
        NIVEL_UI.get(nota["nivel"], st.info)(nota["mensaje"])
    if det.get("top_intenciones"):
        st.caption("Top intenciones: " + ", ".join(f"{t['intencion']} {t['probabilidad']:.0%}"
                                                     for t in det["top_intenciones"]))
    st.caption(f"Regla aplicada: {det.get('regla_aplicada')} · Latencia: {r.get('latencia_ms')} ms")


def barra_lateral():
    ss = st.session_state
    with st.sidebar:
        st.header("🤖 Asistente DTP")

        with st.expander("⚙️ Conexión con la API", expanded=not (ss.salud and ss.salud["ok"])):
            nueva = st.text_input("URL del backend (Cloudflare Tunnel)", value=ss.api_url,
                                  help="Ej.: https://palabras-aleatorias.trycloudflare.com")
            if nueva.rstrip("/") != ss.api_url:
                ss.api_url = nueva.strip().rstrip("/")
                ss.salud = None
            if st.button("🔄 Probar conexión") or ss.salud is None:
                verificar_salud()
        salud = ss.salud or {"ok": False, "datos": "Sin verificar"}
        if salud["ok"]:
            d = salud["datos"]
            vis = "✅" if d["modelos"]["imagen"] else "⚠️ no cargado"
            st.success(f"API en línea · texto ✅ · visión {vis}")
        else:
            st.error(salud["datos"] if isinstance(salud["datos"], str) else "API no disponible")

        st.subheader("💡 ¿Qué puedo preguntar?")
        st.caption("Pasos del DTP, sistemas a usar, errores y escalamiento. Puedes adjuntar una captura de: "
                   "formulario de registro, error de SAP, portal de clientes o confirmación de ticket.")
        for i, ej in enumerate(EJEMPLOS_PREGUNTAS):
            if st.button(ej, key=f"ej_{i}"):
                ss.pendiente = ej

        st.subheader("📊 Último análisis")
        if ss.ultimo:
            panel_analisis(ss.ultimo)
            est = ss.ultimo.get("estado_actualizado", {})
            st.caption(f"Turno {est.get('turno')} · fallbacks consecutivos {est.get('fallbacks_consecutivos')} · "
                       f"paso en memoria: {est.get('ultimo_paso') or '—'}")
            for esc in est.get("escalamientos", []):
                st.caption(f"📌 Folio {esc['folio']} ({esc['tipo']}, turno {esc['turno']})")
        else:
            st.caption("Aún no hay mensajes analizados.")

        st.divider()
        st.subheader("🔒 Limitaciones y confidencialidad")
        st.caption(
            "• Prototipo académico. Las capturas de entrenamiento son **sintéticas y demostrativas**; no se usaron "
            "pantallas, datos ni procedimientos reales de ninguna organización.\n\n"
            "• **No subas capturas con datos personales, de clientes o confidenciales.** Las imágenes se procesan en "
            "memoria y no se almacenan.\n\n"
            "• Las respuestas orientan, pero no sustituyen al DTP oficial ni a tu supervisor. Con capturas reales la "
            "precisión visual puede ser menor (domain shift).\n\n"
            "• Los folios de escalamiento son simulados."
        )
        if st.button("🗑️ Reiniciar conversación"):
            for k in ("mensajes", "estado_agente", "ultimo", "pendiente"):
                ss.pop(k, None)
            ss.uploader_key += 1
            st.rerun()


def mostrar_mensaje(m: dict):
    with st.chat_message("user" if m["rol"] == "user" else "assistant"):
        if m.get("imagen"):
            st.image(m["imagen"], width=240, caption="Captura adjunta")
        st.markdown(m["contenido"])
        meta = m.get("meta")
        if meta:
            accion = meta["accion_agente"]
            if accion == "escalar_ti":
                st.error(f"🚨 Escalado a TI · folio {meta['detalle'].get('folio_escalamiento')}")
            elif accion == "escalar_supervisor":
                st.warning(f"🧑‍💼 Escalado a supervisor · folio {meta['detalle'].get('folio_escalamiento')}")
            with st.expander("🔎 ¿Cómo llegué a esta respuesta?"):
                panel_analisis(meta, compacto=False)
        if m.get("error"):
            st.caption("No se pudo procesar este mensaje.")


# ---------------------------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------------------------
def main():
    inicializar_estado()
    ss = st.session_state
    barra_lateral()

    st.title("Asistente Inteligente Multimodal para DTPs")
    st.caption("Soporte para nuevos colaboradores · NLP (TF-IDF + SVM) · Visión (ResNet50) · Agente híbrido")

    if not ss.mensajes:
        with st.chat_message("assistant"):
            st.markdown("¡Hola! 👋 Pregúntame por un **paso del procedimiento**, el **sistema** que debes usar o "
                        "reporta un **error**. Si tienes una captura de pantalla, adjúntala abajo.")
    for m in ss.mensajes:
        mostrar_mensaje(m)

    # --- Adjuntar captura (turno actual) ---
    with st.expander("📎 Adjuntar captura de pantalla (opcional)", expanded=False):
        c1, c2 = st.columns(2)
        archivo = c1.file_uploader("Sube una imagen", type=FORMATOS, key=f"img_{ss.uploader_key}")
        ejemplos = sorted(p.name for p in DIR_EJEMPLOS.glob("*.png")) if DIR_EJEMPLOS.exists() else []
        ejemplo = c2.selectbox("…o usa una captura sintética de ejemplo", ["(ninguna)"] + ejemplos,
                               key=f"ej_img_{ss.uploader_key}")
        imagen_turno = None
        if archivo is not None:
            imagen_turno = (archivo.name, archivo.getvalue())
        elif ejemplo != "(ninguna)":
            imagen_turno = (ejemplo, (DIR_EJEMPLOS / ejemplo).read_bytes())
        if imagen_turno:
            st.image(imagen_turno[1], width=200, caption=f"Se enviará con tu próximo mensaje: {imagen_turno[0]}")

    texto = st.chat_input("Escribe tu duda sobre el DTP…")
    if ss.pendiente and not texto:
        texto, ss.pendiente = ss.pendiente, None
    if not texto:
        return

    texto = texto.strip()
    if not texto:
        st.toast("Escribe un mensaje antes de enviar.", icon="✍️")
        return
    if imagen_turno:
        problema = validar_imagen(imagen_turno[1])
        if problema:
            st.error(f"🖼️ {problema} El mensaje no se envió; elige otra imagen.")
            return

    msg_usuario = {"rol": "user", "contenido": texto, "imagen": imagen_turno[1] if imagen_turno else None}
    ss.mensajes.append(msg_usuario)
    mostrar_mensaje(msg_usuario)

    with st.chat_message("assistant"):
        with st.spinner("Analizando texto" + (" e imagen…" if imagen_turno else "…")):
            ok, datos = enviar_turno(texto, imagen_turno)
    if ok:
        ss.estado_agente = datos.get("estado_actualizado")
        ss.ultimo = datos
        ss.mensajes.append({"rol": "assistant", "contenido": datos["respuesta"], "meta": datos})
    else:
        ss.mensajes.append({"rol": "assistant", "contenido": f"⚠️ {datos}", "error": True})
    ss.uploader_key += 1          # limpia la imagen adjunta para el siguiente turno
    st.rerun()


main()

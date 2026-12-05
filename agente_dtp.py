"""
agente_dtp.py
=============
Agente inteligente HÍBRIDO que coordina los componentes del asistente multimodal de DTPs.

    ┌──────────────────────────── AgenteAsistenteDTP.procesar() ────────────────────────────┐
    │  1. PERCEPCIÓN                                                                         │
    │     (a) NLP: TF-IDF + SVM calibrado → intención + confianza + top-3 + entidades       │
    │     (b) Visión: ResNet50 → clase de pantalla + confianza (si hay imagen)              │
    │  2. RAZONAMIENTO                                                                       │
    │     (c) Coherencia: ¿el paso mencionado coincide con la pantalla detectada?           │
    │     + memoria conversacional (estado): paso previo, fallbacks consecutivos, folios    │
    │  3. DECISIÓN (reglas de negocio con prioridad)                                        │
    │     R1 error crítico ............................. → escalar_ti (automático)          │
    │     R2 2 fallbacks consecutivos .................. → escalar_supervisor (automático)  │
    │     R3 fuera de dominio / baja confianza ......... → pedir_aclaracion                 │
    │     R4 intenciones empatadas (ambigüedad) ........ → pedir_aclaracion                 │
    │     R5 incoherencia paso ↔ pantalla .............. → pedir_aclaracion (+ guía)        │
    │     R6 consulta de paso sin paso identificable ... → pedir_aclaracion                 │
    │     R7 solicitud explícita de escalar ............ → escalar_supervisor               │
    │     R8 resto ..................................... → responder_guia / cerrar          │
    │  4. ACCIÓN: respuesta + estado actualizado + notas de alerta                          │
    └────────────────────────────────────────────────────────────────────────────────────────┘

Reactivo  → responde a la percepción del turno actual (texto + imagen).
Deliberativo → mantiene estado (memoria multi-turno) y aplica reglas priorizadas sobre ese estado.
"""
from __future__ import annotations

import copy
import io
import json
import logging
import os
import time
import uuid
from datetime import datetime
from difflib import get_close_matches

import numpy as np
from PIL import Image

import base_conocimiento as bc
from nlp_utils import normalizar_texto  # noqa: F401  (además, registra el módulo para joblib)

log = logging.getLogger("agente_dtp")

# Medias de ImageNet en orden BGR (equivalente a tf.keras.applications.resnet50.preprocess_input, modo "caffe")
_MEDIA_IMAGENET_BGR = np.array([103.939, 116.779, 123.68], dtype="float32")

ACCIONES = ("responder_guia", "pedir_aclaracion", "escalar_ti", "escalar_supervisor", "cerrar_conversacion")


class AgenteAsistenteDTP:
    """Agente híbrido (reglas de negocio + modelos ML/DL + estado conversacional)."""

    def __init__(self, modelo_texto, modelo_imagen=None, clases_imagen=None, umbral_texto=bc.UMBRAL_TEXTO,
                 umbral_imagen=bc.UMBRAL_IMAGEN, img_size=224, metadatos=None):
        self.modelo_texto = modelo_texto
        self.modelo_imagen = modelo_imagen
        self.clases_imagen = list(clases_imagen or [])
        self.umbral_texto = float(umbral_texto)
        self.umbral_imagen = float(umbral_imagen)
        self.img_size = int(img_size)
        self.metadatos = metadatos or {}

        # Vectorizador de palabras: sirve para detectar mensajes sin NINGUNA palabra conocida (fuera de dominio)
        self._vect_palabras = dict(modelo_texto.named_steps["tfidf"].transformer_list)["palabras"]
        self._palabras_clave = sorted({w for tipos in bc.CATALOGO_ENTIDADES.values() for claves in tipos.values()
                                       for k in claves for w in k.split() if not w.isdigit()})

    # ------------------------------------------------------------------------------------------
    # Carga
    # ------------------------------------------------------------------------------------------
    @classmethod
    def desde_directorio(cls, ruta="modelos", cargar_imagen=True):
        """Carga modelo_texto.joblib, modelo_resnet50.keras y clases.json desde `ruta`."""
        import joblib

        with open(os.path.join(ruta, "clases.json"), encoding="utf-8") as f:
            meta = json.load(f)
        modelo_texto = joblib.load(os.path.join(ruta, "modelo_texto.joblib"))

        modelo_imagen = None
        ruta_keras = os.path.join(ruta, "modelo_resnet50.keras")
        if cargar_imagen and os.path.exists(ruta_keras):
            import tensorflow as tf  # import diferido: el agente funciona en modo solo-texto sin TensorFlow

            modelo_imagen = tf.keras.models.load_model(ruta_keras, compile=False)
        elif cargar_imagen:
            log.warning("No se encontró %s: el agente funcionará en modo solo texto.", ruta_keras)

        return cls(modelo_texto, modelo_imagen, clases_imagen=meta["clases_imagen"],
                   umbral_texto=meta.get("umbral_texto", bc.UMBRAL_TEXTO),
                   umbral_imagen=meta.get("umbral_imagen", bc.UMBRAL_IMAGEN),
                   img_size=meta.get("img_size", 224), metadatos=meta)

    def calentar(self):
        """Ejecuta una inferencia de prueba para que la primera petición real no sea lenta."""
        self.analizar_texto("hola")
        if self.modelo_imagen is not None:
            self.analizar_imagen(Image.new("RGB", (self.img_size, self.img_size), (240, 240, 240)))

    @property
    def imagen_disponible(self) -> bool:
        return self.modelo_imagen is not None

    # ------------------------------------------------------------------------------------------
    # Estado conversacional
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def estado_inicial() -> dict:
        return {
            "turno": 0,
            "fallbacks_consecutivos": 0,
            "ultima_intencion": None,
            "ultimo_paso": None,
            "ultimo_sistema": None,
            "ultima_clase_imagen": None,
            "historial_intenciones": [],
            "escalamientos": [],
            "conversacion_cerrada": False,
        }

    def _normalizar_estado(self, estado, historial) -> dict:
        """Combina el estado recibido con los valores por defecto (tolera claves faltantes o tipos erróneos)."""
        base = self.estado_inicial()
        if isinstance(estado, dict):
            for k, v in estado.items():
                if k in base and (base[k] is None or isinstance(v, type(base[k]))):
                    base[k] = copy.deepcopy(v)
        elif isinstance(historial, list) and historial:
            # Sin estado pero con historial: al menos se reconstruye el número de turno
            base["turno"] = sum(1 for m in historial if isinstance(m, dict) and m.get("rol") in ("user", "usuario"))
        return base

    # ------------------------------------------------------------------------------------------
    # (a) Percepción textual
    # ------------------------------------------------------------------------------------------
    def analizar_texto(self, texto: str) -> dict:
        """Clasifica la intención. Devuelve intención final (con regla de rechazo), confianza y top-3."""
        if self._vect_palabras.transform([texto]).nnz == 0:
            # Ninguna palabra (stem) del mensaje existe en el vocabulario de entrenamiento -> fuera de dominio
            return {"intencion": "desconocida", "intencion_modelo": "desconocida", "confianza": 0.0,
                    "top": [], "fuera_vocabulario": True}
        probas = self.modelo_texto.predict_proba([texto])[0]
        orden = np.argsort(probas)[::-1]
        top = [{"intencion": str(self.modelo_texto.classes_[i]), "probabilidad": round(float(probas[i]), 4)}
               for i in orden[:3]]
        intencion_modelo, confianza = top[0]["intencion"], float(probas[orden[0]])
        intencion = intencion_modelo
        if intencion_modelo == "desconocida" or confianza < self.umbral_texto:
            intencion = "desconocida"
        return {"intencion": intencion, "intencion_modelo": intencion_modelo, "confianza": round(confianza, 4),
                "top": top, "fuera_vocabulario": False}

    def _corregir_erratas(self, texto_normalizado: str) -> str:
        """Reemplaza tokens parecidos a una palabra clave (similitud >= 0.8) por la palabra clave ("pasoo" -> "paso")."""
        salida = []
        for tok in texto_normalizado.split():
            if tok not in self._palabras_clave and len(tok) >= 4:
                cercanos = get_close_matches(tok, self._palabras_clave, n=1, cutoff=0.8)
                tok = cercanos[0] if cercanos else tok
            salida.append(tok)
        return " ".join(salida)

    def detectar_entidades(self, texto: str) -> dict:
        """Detecta entidades 'paso' y 'sistema' con el catálogo de base_conocimiento (tolerando erratas)."""
        norm = " " + self._corregir_erratas(normalizar_texto(texto)) + " "
        encontradas = {}
        for tipo, valores in bc.CATALOGO_ENTIDADES.items():
            for valor, claves in valores.items():
                if any(f" {k} " in norm or (len(k) > 4 and k in norm) for k in claves):
                    encontradas.setdefault(tipo, []).append(valor)
        return encontradas

    @staticmethod
    def detectar_palabras_criticas(texto: str) -> list[str]:
        norm = " " + normalizar_texto(texto) + " "
        return [p for p in bc.PALABRAS_CRITICAS if f" {p} " in norm or (len(p) > 6 and p in norm)]

    # ------------------------------------------------------------------------------------------
    # (b) Percepción visual
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _abrir_imagen(imagen) -> Image.Image:
        """Acepta PIL.Image, bytes, ruta de archivo o arreglo numpy."""
        if isinstance(imagen, Image.Image):
            return imagen.convert("RGB")
        if isinstance(imagen, (bytes, bytearray)):
            return Image.open(io.BytesIO(imagen)).convert("RGB")
        if isinstance(imagen, (str, os.PathLike)):
            return Image.open(imagen).convert("RGB")
        if isinstance(imagen, np.ndarray):
            return Image.fromarray(imagen.astype("uint8")).convert("RGB")
        raise TypeError(f"Tipo de imagen no soportado: {type(imagen).__name__}")

    def _preparar_para_resnet(self, img: Image.Image) -> np.ndarray:
        """Redimensiona a 224x224 y aplica el preprocesamiento de ResNet50 (RGB->BGR y resta de medias ImageNet)."""
        arr = np.asarray(img.resize((self.img_size, self.img_size)), dtype="float32")[..., ::-1]
        return np.expand_dims(arr - _MEDIA_IMAGENET_BGR, axis=0)

    def analizar_imagen(self, imagen) -> dict | None:
        """Clasifica la captura. Devuelve None si no hay modelo visual cargado."""
        if self.modelo_imagen is None:
            return None
        img = self._abrir_imagen(imagen)
        probas = np.asarray(self.modelo_imagen.predict(self._preparar_para_resnet(img), verbose=0))[0]
        orden = np.argsort(probas)[::-1]
        top = [{"clase": self.clases_imagen[i], "probabilidad": round(float(probas[i]), 4)} for i in orden[:2]]
        confianza = float(probas[orden[0]])
        return {"clase": top[0]["clase"], "confianza": round(confianza, 4), "top": top,
                "confiable": confianza >= self.umbral_imagen}

    # ------------------------------------------------------------------------------------------
    # (c) Verificación de coherencia
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def verificar_coherencia(entidades: dict, analisis_imagen: dict | None) -> dict:
        pasos = set(entidades.get("paso", []))
        if not analisis_imagen or not analisis_imagen["confiable"]:
            return {"resultado": "sin_imagen_confiable", "detalle": "No hay una captura confiable para comparar."}
        info = bc.INFO_IMAGEN[analisis_imagen["clase"]]
        if not pasos:
            return {"resultado": "no_verificable", "detalle": "El mensaje no menciona un paso concreto.",
                    "etapa_imagen": info["etapa"]}
        if pasos & info["pasos"]:
            return {"resultado": "coherente", "detalle": f"El paso mencionado corresponde a «{info['etapa']}».",
                    "etapa_imagen": info["etapa"]}
        return {"resultado": "incoherente", "pasos_texto": sorted(pasos), "etapa_imagen": info["etapa"],
                "detalle": f"Mencionas {', '.join(sorted(pasos))}, pero la captura corresponde a «{info['etapa']}»."}

    # ------------------------------------------------------------------------------------------
    # (d) Decisión + ejecución
    # ------------------------------------------------------------------------------------------
    @staticmethod
    def _folio() -> str:
        return f"ESC-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:6].upper()}"

    def _resolver_ambiguedad(self, analisis_txt, entidades, criticas):
        """Si las 2 intenciones más probables están casi empatadas, intenta desempatar con entidades (regla
        simbólica). Devuelve (intencion_resuelta | None, es_ambigua)."""
        top = analisis_txt["top"]
        if analisis_txt["intencion"] == "desconocida" or len(top) < 2:
            return None, False
        (i1, p1), (i2, p2) = (top[0]["intencion"], top[0]["probabilidad"]), (top[1]["intencion"], top[1]["probabilidad"])
        if i2 == "desconocida" or (p1 - p2) >= bc.MARGEN_AMBIGUEDAD:
            return None, False
        candidatas = {i1, i2}
        if criticas and "escalar_duda" in candidatas:
            return "escalar_duda", False
        if entidades.get("paso") and "consultar_paso" in candidatas:
            return "consultar_paso", False
        if entidades.get("sistema") and "solicitar_herramienta_sistema" in candidatas:
            return "solicitar_herramienta_sistema", False
        if candidatas == {"saludo", "despedida"}:
            return i1, False
        return None, True

    def procesar(self, texto: str, imagen=None, estado: dict | None = None, historial: list | None = None) -> dict:
        """Punto de entrada único. Devuelve el diccionario estructurado de la respuesta del agente."""
        t0 = time.perf_counter()
        estado = self._normalizar_estado(estado, historial)
        estado["turno"] += 1
        estado["conversacion_cerrada"] = False
        notas, partes = [], []

        def alerta(codigo, mensaje, nivel="info"):
            notas.append({"codigo": codigo, "nivel": nivel, "mensaje": mensaje})

        # ---------------- 1. Percepción ----------------
        txt = self.analizar_texto(texto)
        entidades = self.detectar_entidades(texto)
        criticas = self.detectar_palabras_criticas(texto)
        intencion = txt["intencion"]

        img = None
        if imagen is not None:
            if self.modelo_imagen is None:
                alerta("modelo_visual_no_disponible", "Se recibió una imagen, pero el modelo visual no está cargado; "
                       "se respondió solo con el texto.", "advertencia")
            else:
                img = self.analizar_imagen(imagen)
                if not img["confiable"]:
                    alerta("imagen_no_confiable", f"La captura se parece a «{img['clase']}», pero con confianza "
                           f"{img['confianza']:.0%} (< {self.umbral_imagen:.0%}); no se usó para decidir.", "advertencia")
        img_ok = img if (img and img["confiable"]) else None
        info_img = bc.INFO_IMAGEN.get(img_ok["clase"]) if img_ok else None

        # ---------------- 2. Razonamiento ----------------
        coherencia = self.verificar_coherencia(entidades, img)
        resuelta, ambigua = self._resolver_ambiguedad(txt, entidades, criticas)
        if resuelta and resuelta != intencion:
            alerta("ambiguedad_resuelta_por_reglas", f"Empate entre intenciones resuelto con entidades → {resuelta}.")
            intencion = resuelta

        # Paso de referencia: texto > imagen > memoria del turno anterior
        pasos_txt = entidades.get("paso", [])
        if pasos_txt:
            paso, fuente_paso = pasos_txt[0], "texto"
        elif info_img:
            paso, fuente_paso = next((p for p, c in bc.PANTALLA_ESPERADA_POR_PASO.items()
                                      if c == img_ok["clase"]), None), "imagen"
        elif estado["ultimo_paso"]:
            paso, fuente_paso = estado["ultimo_paso"], "memoria"
        else:
            paso, fuente_paso = None, None
        sistema = (entidades.get("sistema") or [None])[0]

        es_critico = bool(criticas) or bool(info_img and info_img["es_error"] and intencion == "escalar_duda")
        if info_img and info_img["es_error"] and not es_critico:
            alerta("pantalla_de_error_detectada", "La captura muestra una pantalla de error de SAP.", "advertencia")

        # ---------------- 3. Decisión (reglas priorizadas) ----------------
        folio, regla = None, None
        if info_img:
            partes.append(f"🖼️ En la captura veo **{info_img['descripcion']}** (etapa: {info_img['etapa']}).")

        if es_critico:                                                                         # R1
            regla, accion, folio = "R1_error_critico", "escalar_ti", self._folio()
            motivo = (f"palabras clave críticas: {', '.join(criticas)}" if criticas
                      else "pantalla de error de SAP + solicitud de escalamiento")
            alerta("error_critico", f"Error crítico detectado ({motivo}). Escalamiento automático a TI.", "critico")
            partes.append(f"🚨 **Detecté un error crítico y lo escalé automáticamente a la {bc.CONTACTO_TI}.** "
                          f"Folio de seguimiento: **{folio}**.")
            partes.append("Mientras tanto: no repitas la operación, conserva la captura completa del error y anota el "
                          "paso en el que estabas." + (f" Paso detectado: **{paso}**." if paso else ""))
            estado["fallbacks_consecutivos"] = 0

        elif intencion == "desconocida" and not info_img:
            estado["fallbacks_consecutivos"] += 1
            if estado["fallbacks_consecutivos"] >= bc.MAX_FALLBACKS:                            # R2
                regla, accion, folio = "R2_fallbacks_consecutivos", "escalar_supervisor", self._folio()
                alerta("escalamiento_por_fallbacks", f"{estado['fallbacks_consecutivos']} mensajes consecutivos sin "
                       "entender. Escalamiento automático a supervisor.", "critico")
                partes.append(f"No he logrado entender tus últimos {estado['fallbacks_consecutivos']} mensajes, así "
                              f"que **escalé tu caso a {bc.CONTACTO_SUPERVISOR}** para que te apoye directamente. "
                              f"Folio: **{folio}**.")
                estado["fallbacks_consecutivos"] = 0
            else:                                                                              # R3
                regla, accion = "R3_fuera_de_dominio", "pedir_aclaracion"
                alerta("fallback", f"Intención no reconocida (confianza {txt['confianza']:.0%}). "
                       f"Fallback {estado['fallbacks_consecutivos']}/{bc.MAX_FALLBACKS}.", "advertencia")
                partes.append(bc.RESPUESTA_TEXTO["desconocida"])

        elif intencion == "desconocida" and info_img:                                          # R3 (con imagen)
            regla, accion = "R3_texto_no_entendido_con_imagen", "pedir_aclaracion"
            estado["fallbacks_consecutivos"] = 0
            partes.append("No entendí del todo tu pregunta, pero con base en la captura puedo ayudarte con esa etapa. "
                          "¿Quieres saber **qué hacer** en este paso, **qué sistema** usar o **a quién escalar**?")

        elif ambigua:                                                                          # R4
            regla, accion = "R4_ambiguedad", "pedir_aclaracion"
            estado["fallbacks_consecutivos"] = 0
            o1, o2 = (bc.NOMBRE_INTENCION.get(t["intencion"], t["intencion"]) for t in txt["top"][:2])
            alerta("ambiguedad", f"Intenciones casi empatadas: {txt['top'][0]['intencion']} vs "
                   f"{txt['top'][1]['intencion']}.", "advertencia")
            partes.append(f"Quiero asegurarme de entenderte: ¿necesitas **{o1}** o **{o2}**?")

        elif coherencia["resultado"] == "incoherente":                                         # R5
            regla, accion = "R5_incoherencia_paso_pantalla", "pedir_aclaracion"
            estado["fallbacks_consecutivos"] = 0
            alerta("incoherencia_paso_pantalla", coherencia["detalle"], "advertencia")
            partes.append(f"⚠️ {coherencia['detalle']} Verifica que estés en la pantalla correcta.")
            partes.append(bc.GUIA_PASOS.get(paso, ""))
            partes.append(f"¿Confirmas que estás en **{paso}** o en **{coherencia['etapa_imagen']}**?")

        elif intencion == "consultar_paso" and paso is None:                                   # R6
            regla, accion = "R6_paso_no_identificado", "pedir_aclaracion"
            estado["fallbacks_consecutivos"] = 0
            partes.append(bc.RESPUESTA_TEXTO["consultar_paso"])

        elif intencion == "escalar_duda":                                                      # R7
            regla, accion, folio = "R7_solicitud_de_escalamiento", "escalar_supervisor", self._folio()
            estado["fallbacks_consecutivos"] = 0
            guia = bc.GUIA_COMBINADA.get((intencion, img_ok["clase"])) if img_ok else None
            partes.append(guia or bc.RESPUESTA_TEXTO["escalar_duda"])
            partes.append(f"Registré la solicitud de escalamiento con folio **{folio}** para que "
                          f"{bc.CONTACTO_SUPERVISOR} le dé seguimiento.")

        else:                                                                                  # R8
            regla = "R8_respuesta_guiada"
            accion = "cerrar_conversacion" if intencion == "despedida" else "responder_guia"
            estado["fallbacks_consecutivos"] = 0
            guia = bc.GUIA_COMBINADA.get((intencion, img_ok["clase"])) if img_ok else None
            if intencion == "consultar_paso":
                if fuente_paso == "memoria":
                    alerta("contexto_previo", f"No mencionaste paso; se usó el del turno anterior ({paso}).")
                    partes.append(f"Continuando con **{paso}** (lo mencionaste antes):")
                partes.append(guia if (guia and fuente_paso == "imagen") else bc.GUIA_PASOS.get(paso, guia or ""))
            elif intencion == "solicitar_herramienta_sistema":
                partes.extend(bc.GUIA_SISTEMAS[s] for s in entidades.get("sistema", []))
                if guia:
                    partes.append(guia)
                elif not sistema:
                    partes.append(bc.GUIA_PASOS[paso] if (paso and fuente_paso == "texto")
                                  else bc.RESPUESTA_TEXTO[intencion])
            else:
                partes.append(guia or bc.RESPUESTA_TEXTO[intencion])
            if intencion == "despedida":
                estado["conversacion_cerrada"] = True

        # ---------------- 4. Actualización del estado ----------------
        if folio:
            estado["escalamientos"].append({"folio": folio, "tipo": accion, "turno": estado["turno"]})
        estado["ultima_intencion"] = intencion
        estado["historial_intenciones"] = (estado["historial_intenciones"] + [intencion])[-bc.MAX_HISTORIAL_ESTADO:]
        if pasos_txt or (paso and fuente_paso == "imagen"):
            estado["ultimo_paso"] = paso
        if sistema:
            estado["ultimo_sistema"] = sistema
        if img_ok:
            estado["ultima_clase_imagen"] = img_ok["clase"]

        respuesta = "\n\n".join(p for p in partes if p)
        tiempo_ms = round((time.perf_counter() - t0) * 1000, 1)
        log.info("turno=%s intencion=%s conf=%.2f img=%s accion=%s regla=%s %sms", estado["turno"], intencion,
                 txt["confianza"], img["clase"] if img else None, accion, regla, tiempo_ms)

        return {
            "respuesta": respuesta,
            "intencion": intencion,
            "confianza_texto": txt["confianza"],
            "entidades": entidades,
            "clase_imagen": img["clase"] if img else None,
            "confianza_imagen": img["confianza"] if img else None,
            "accion_agente": accion,
            "estado_actualizado": estado,
            "notas_de_alerta": notas,
            "detalle": {
                "regla_aplicada": regla,
                "intencion_modelo": txt["intencion_modelo"],
                "top_intenciones": txt["top"],
                "top_imagen": img["top"] if img else [],
                "imagen_confiable": bool(img_ok),
                "coherencia": coherencia,
                "paso_resuelto": paso,
                "fuente_paso": fuente_paso,
                "palabras_criticas": criticas,
                "folio_escalamiento": folio,
                "tiempo_ms": tiempo_ms,
            },
        }

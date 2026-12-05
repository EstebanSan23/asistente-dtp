"""
base_conocimiento.py
====================
Componente SIMBÓLICO del agente híbrido: conocimiento del dominio DTP y reglas de negocio.

Todo lo que está aquí es editable sin reentrenar modelos. Los textos son DEMOSTRATIVOS: deben reemplazarse
por el contenido de los DTPs reales cuando se cuente con autorización de la organización.
"""

# ------------------------------------------------------------------------------------------------
# Umbrales y reglas del agente
# ------------------------------------------------------------------------------------------------
UMBRAL_TEXTO = 0.45          # por debajo -> intención "desconocida" (fallback)
UMBRAL_IMAGEN = 0.60         # por debajo -> la captura no se considera confiable
MARGEN_AMBIGUEDAD = 0.12     # si top1 - top2 < margen (ambas intenciones de dominio) -> pedir aclaración
MAX_FALLBACKS = 2            # fallbacks consecutivos que disparan el escalamiento automático
MAX_HISTORIAL_ESTADO = 10    # intenciones recientes que se guardan en el estado

CONTACTO_TI = "Mesa de Ayuda de TI (ext. 1234 · soporte.ti@empresa-demo.com)"
CONTACTO_SUPERVISOR = "tu líder de proceso / supervisor de turno"

# Palabras que indican un error CRÍTICO (bloquea la operación o hay riesgo de pérdida de información).
# Se comparan contra el texto normalizado (sin acentos).
PALABRAS_CRITICAS = [
    "se cayo", "caido", "congelo", "se trabo", "perdi", "perdida", "bloquearon", "bloqueado",
    "urgente", "me urge", "no puedo continuar", "no puedo avanzar", "no guarda", "no me deja",
    "datos borrados", "se borro",
]

# ------------------------------------------------------------------------------------------------
# Conocimiento de las pantallas (clases del modelo visual)
# ------------------------------------------------------------------------------------------------
INFO_IMAGEN = {
    "pantalla_error_sap": {"descripcion": "una pantalla de error de SAP", "pasos": {"validacion"},
                           "etapa": "Validación (SAP)", "es_error": True},
    "formulario_registro": {"descripcion": "el formulario de registro", "pasos": {"paso 1", "paso 2"},
                            "etapa": "Paso 1 – Registro inicial", "es_error": False},
    "portal_clientes": {"descripcion": "el Portal de clientes", "pasos": {"paso 3", "aprobacion", "cierre"},
                        "etapa": "Paso 3 – Envío a revisión", "es_error": False},
    "confirmacion_ticket": {"descripcion": "una confirmación de ticket creado", "pasos": {"cierre"},
                            "etapa": "Cierre", "es_error": False},
}

# ------------------------------------------------------------------------------------------------
# Catálogo de entidades (paso y sistema)
# ------------------------------------------------------------------------------------------------
CATALOGO_ENTIDADES = {
    "sistema": {"sap": ["sap"], "excel": ["excel"], "portal": ["portal"],
                "formulario": ["formulario", "formato"]},
    "paso": {"paso 1": ["paso 1", "paso uno", "primer paso"],
             "paso 2": ["paso 2", "paso dos", "segundo paso"],
             "paso 3": ["paso 3", "paso tres", "tercer paso"],
             "validacion": ["validacion", "validar", "valido"],
             "aprobacion": ["aprobacion", "aprobar", "apruebo"],
             "cierre": ["cierre", "cerrar", "cierro"]},
}

# Pantalla que se espera ver en cada paso (para la verificación de coherencia inversa)
PANTALLA_ESPERADA_POR_PASO = {
    "paso 1": "formulario_registro", "paso 2": "formulario_registro", "validacion": "pantalla_error_sap",
    "paso 3": "portal_clientes", "aprobacion": "portal_clientes", "cierre": "confirmacion_ticket",
}

# ------------------------------------------------------------------------------------------------
# Guía por paso (se usa cuando el usuario menciona un paso, en este turno o en turnos anteriores)
# ------------------------------------------------------------------------------------------------
GUIA_PASOS = {
    "paso 1": "**Paso 1 – Registro inicial:** abre el formulario de registro, captura cliente, folio y tipo de DTP, "
              "completa todos los campos obligatorios y pulsa «Enviar».",
    "paso 2": "**Paso 2 – Captura de detalle:** descarga la plantilla oficial de Excel, captura el detalle de la "
              "operación y verifica que el folio coincida con el del Paso 1.",
    "validacion": "**Validación (SAP):** ingresa a SAP con tu usuario, consulta el folio y compara los datos contra la "
                  "evidencia. Si aparece un error que no está en el manual, NO fuerces el registro: escálalo.",
    "aprobacion": "**Aprobación:** llena el formato oficial de aprobación y envíalo desde el Portal de clientes a tu "
                  "líder de proceso. No avances al cierre sin la aprobación registrada.",
    "paso 3": "**Paso 3 – Envío a revisión:** en el Portal de clientes revisa que todos los campos estén completos, "
              "adjunta la evidencia y envía el caso a revisión.",
    "cierre": "**Cierre:** cuando aparezca la confirmación del ticket, registra el folio, confirma el resultado al "
              "cliente y archiva la evidencia en la carpeta del caso.",
}

# ------------------------------------------------------------------------------------------------
# Respuestas base por intención (solo texto)
# ------------------------------------------------------------------------------------------------
RESPUESTA_TEXTO = {
    "saludo": "¡Hola! 👋 Soy tu asistente de DTPs. Puedo orientarte con los pasos del procedimiento, los sistemas "
              "que debes usar y el escalamiento de fallas. Si tienes una captura de pantalla, adjúntala.",
    "consultar_paso": "Con gusto te guío con el procedimiento. ¿En qué paso estás? (paso 1, paso 2, validación, "
                      "aprobación, paso 3 o cierre). También puedes adjuntar una captura para ubicarte.",
    "solicitar_herramienta_sistema": "Las herramientas del DTP son: **formulario de registro** (Paso 1), **Excel** "
                                     "(Paso 2), **SAP** (validación), **Portal de clientes** (aprobación, Paso 3 y "
                                     "cierre).",
    "escalar_duda": f"Si es una falla no contemplada en el manual, escálala con {CONTACTO_SUPERVISOR} o con la "
                    f"{CONTACTO_TI} e incluye una captura del problema y el paso en el que estás.",
    "despedida": "¡Gracias por usar el asistente de DTPs! 😊 Mucho éxito en tu entrenamiento.",
    "desconocida": "No logré entender tu consulta. Puedes preguntarme, por ejemplo: «¿qué hago en el paso 2?», "
                   "«¿qué sistema uso para validar?» o «tengo un error que no está en el manual».",
}

# Herramienta por sistema mencionado
GUIA_SISTEMAS = {
    "sap": "**SAP** se usa en la Validación: consulta el folio y compara contra la evidencia.",
    "excel": "**Excel** se usa en el Paso 2 con la plantilla oficial de captura de detalle.",
    "portal": "El **Portal de clientes** se usa para aprobaciones, envío a revisión (Paso 3) y cierre.",
    "formulario": "El **formulario de registro** es el formato oficial del Paso 1.",
}

# ------------------------------------------------------------------------------------------------
# Guía combinada texto + imagen: (intención, clase_imagen) -> orientación
# ------------------------------------------------------------------------------------------------
GUIA_COMBINADA = {
    ("escalar_duda", "pantalla_error_sap"):
        "Es un error de SAP no contemplado: detén la validación, toma captura completa y levanta un ticket con la "
        f"{CONTACTO_TI} indicando el paso y tu número de empleado.",
    ("consultar_paso", "pantalla_error_sap"):
        "Estás en la Validación dentro de SAP y apareció un error. Revisa que los datos capturados en el Paso 1 estén "
        "completos y coincidan con la evidencia; si el mensaje persiste, escálalo a TI.",
    ("solicitar_herramienta_sistema", "pantalla_error_sap"):
        "SAP sí es la herramienta correcta para la Validación; el problema es el error mostrado. Léelo con calma y, si "
        "no aparece en el manual, escálalo a TI.",
    ("consultar_paso", "formulario_registro"):
        "Estás en el Paso 1: captura cliente, folio y tipo de DTP, completa los campos obligatorios y pulsa «Enviar». "
        "Después continúa con el Paso 2 en Excel.",
    ("solicitar_herramienta_sistema", "formulario_registro"):
        "Ese es el formato oficial de registro (Paso 1). Al terminarlo, captura el detalle en la plantilla de Excel "
        "(Paso 2).",
    ("escalar_duda", "formulario_registro"):
        f"Si el formulario no te deja guardar o enviar y no está en el manual, escálalo con {CONTACTO_SUPERVISOR} "
        "adjuntando una captura de los campos con problema.",
    ("consultar_paso", "portal_clientes"):
        "Estás en el Portal de clientes (Paso 3): revisa que todos los campos estén completos, envía el caso a "
        "revisión y espera la confirmación del ticket.",
    ("solicitar_herramienta_sistema", "portal_clientes"):
        "Correcto, el Portal de clientes se usa para enviar el caso (Paso 3) y confirmar el cierre al cliente.",
    ("escalar_duda", "portal_clientes"):
        f"Si el portal no carga o no permite enviar, escálalo a la {CONTACTO_TI} con una captura de la pantalla.",
    ("consultar_paso", "confirmacion_ticket"):
        "El ticket ya fue creado, así que estás en el Cierre: registra el folio, confirma el resultado al cliente y "
        "archiva la evidencia.",
    ("solicitar_herramienta_sistema", "confirmacion_ticket"):
        "El ticket se genera desde el Portal de clientes; para el cierre solo necesitas ese folio y archivar la "
        "evidencia.",
    ("escalar_duda", "confirmacion_ticket"):
        f"Ya existe un ticket: comparte el folio con {CONTACTO_SUPERVISOR} para que le dé seguimiento.",
    ("despedida", "confirmacion_ticket"):
        "¡Excelente! Tu ticket quedó confirmado y el procedimiento está cerrado. ¡Mucho éxito en tu entrenamiento!",
}

# Nombres legibles de las intenciones (para pedir aclaraciones)
NOMBRE_INTENCION = {
    "saludo": "saludar", "consultar_paso": "consultar un paso del procedimiento",
    "solicitar_herramienta_sistema": "saber qué sistema o herramienta usar",
    "escalar_duda": "reportar un problema o escalar una duda", "despedida": "terminar la conversación",
}

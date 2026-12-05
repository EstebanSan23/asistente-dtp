# 🤖 Asistente Inteligente Multimodal para Soporte de DTPs

Asistente web para **nuevos colaboradores (new hires)** que resuelve dudas sobre los *Desktop Procedure Standards* (DTPs) a partir de **texto** y **capturas de pantalla**, coordinado por un **agente inteligente híbrido**.

| Componente | Tecnología |
|---|---|
| NLP | Normalización + `RegexpTokenizer` + stopwords ES (conserva *no*/*sin*) + `SnowballStemmer` → `FeatureUnion` TF-IDF (palabras 1-2 + caracteres 2-4) → `LinearSVC` calibrado. 5 intenciones + clase `desconocida` (umbral 0.45) |
| Visión | ResNet50 (ImageNet, congelada) + GAP + Dropout(0.3) + Dense(64) + Dense(4) · 224×224 · umbral 0.60 |
| Agente | Híbrido: reglas de negocio priorizadas + modelos ML/DL + estado conversacional multi-turno |
| Backend | API REST Flask (`/health`, `/metricas`, `/asistente`) en Google Colab, expuesta con Cloudflare Tunnel |
| Frontend | Streamlit Community Cloud |

> 🔒 **Datos sintéticos:** por confidencialidad, las capturas de pantalla son **sintéticas y demostrativas**. No se usan pantallas, datos ni procedimientos reales de ninguna organización.

---

## Arquitectura

```mermaid
flowchart LR
    U[👤 New hire] -->|texto + captura| ST[Streamlit Cloud<br/>frontend/app_streamlit.py]
    ST -->|HTTPS multipart<br/>texto, imagen, estado| CF[Cloudflare Tunnel<br/>*.trycloudflare.com]
    CF --> API[Flask API<br/>api_flask.py · Colab]
    API --> AG[AgenteAsistenteDTP<br/>agente_dtp.py]
    AG --> NLP[NLP: TF-IDF + SVM<br/>modelo_texto.joblib]
    AG --> CNN[Visión: ResNet50<br/>modelo_resnet50.keras]
    AG --> KB[Reglas y conocimiento<br/>base_conocimiento.py]
    AG -->|respuesta, intención, confianzas,<br/>entidades, acción, estado, alertas| API
    API -->|JSON| ST
```

### Flujo de coordinación del agente (`AgenteAsistenteDTP.procesar`)

1. **Percepción** – (a) NLP → intención, confianza, top-3, entidades (*paso*, *sistema*), palabras críticas; (b) ResNet50 → clase de pantalla y confianza (si hay imagen).
2. **Razonamiento** – (c) coherencia *paso mencionado ↔ pantalla detectada*; resolución de empates entre intenciones con entidades; memoria del estado (paso previo, fallbacks consecutivos, folios).
3. **Decisión** (reglas con prioridad):

| Regla | Condición | Acción |
|---|---|---|
| R1 | Error crítico (palabras clave como «se congeló», «perdí», «urgente», o pantalla de error SAP + escalar) | `escalar_ti` (automático, folio) |
| R2 | 2 fallbacks consecutivos | `escalar_supervisor` (automático, folio) |
| R3 | Fuera de dominio o confianza < 0.45 | `pedir_aclaracion` |
| R4 | Top-2 intenciones casi empatadas (margen < 0.12) | `pedir_aclaracion` |
| R5 | Paso del texto ≠ pantalla detectada | `pedir_aclaracion` + guía |
| R6 | Consulta de paso sin paso identificable (ni en texto, imagen ni memoria) | `pedir_aclaracion` |
| R7 | Solicitud explícita de escalar | `escalar_supervisor` |
| R8 | Resto | `responder_guia` / `cerrar_conversacion` |

4. **Acción** – devuelve: `respuesta`, `intencion`, `confianza_texto`, `entidades`, `clase_imagen`, `confianza_imagen`, `accion_agente`, `estado_actualizado`, `notas_de_alerta` (+ `detalle` con regla aplicada, top-k, coherencia y latencia).

---

## Estructura del repositorio

```
asistente-dtp/
├── nlp_utils.py              # Preprocesamiento compartido (evita errores de pickle con joblib)
├── dataset_texto.py          # Corpus de intenciones
├── generar_dataset_dtp.py    # Generador de capturas sintéticas (4 clases)
├── base_conocimiento.py      # Reglas de negocio, umbrales y guías del DTP (componente simbólico)
├── entrenar_y_guardar.py     # Entrena y guarda modelos en modelos/
├── agente_dtp.py             # Clase AgenteAsistenteDTP (agente híbrido)
├── api_flask.py              # API REST
├── pruebas_funcionales.py    # Pruebas E2E → resultados_pruebas.csv / .md
├── despliegue_colab.ipynb    # Colab: entrenar + Flask + Cloudflare Tunnel
├── requirements.txt          # Backend (Colab)
├── .streamlit/               # config.toml + secrets.toml.example
└── frontend/
    ├── app_streamlit.py      # Interfaz web
    ├── requirements.txt      # Solo streamlit, requests, pillow (despliegue ligero)
    └── ejemplos/             # Capturas sintéticas para la demo
```

> **¿Por qué `frontend/` tiene su propio `requirements.txt`?** Streamlit Community Cloud busca primero el archivo de dependencias en la carpeta del *entrypoint*. Así la app no instala TensorFlow (~600 MB), que solo necesita el backend.

### Nota sobre la serialización con joblib
`joblib` no guarda el código de `preprocesar_texto`, solo la referencia `módulo.función`. Si la función se define en un notebook o en el script principal queda como `__main__.preprocesar_texto` y Flask falla con `AttributeError: Can't get attribute 'preprocesar_texto'`. Por eso vive en `nlp_utils.py`; `entrenar_y_guardar.py` verifica con un `assert` que la referencia sea `nlp_utils` y recarga el modelo antes de terminar. Entrena y sirve **en el mismo entorno** (mismas versiones de scikit-learn y TensorFlow).

---

## Ejecución local (opcional)

```bash
pip install -r requirements.txt
python entrenar_y_guardar.py            # o --solo-texto para una prueba rápida sin TensorFlow
python api_flask.py                     # http://localhost:5000/health
# en otra terminal
pip install -r frontend/requirements.txt
streamlit run frontend/app_streamlit.py
python pruebas_funcionales.py           # evidencias de pruebas
```

---

## Despliegue paso a paso

### A. Subir el proyecto a GitHub
1. Crea un repositorio **público** en GitHub, por ejemplo `asistente-dtp` (sin README para evitar conflictos).
2. En la carpeta del proyecto:
   ```bash
   git init
   git add .
   git commit -m "Versión final: asistente multimodal DTP"
   git branch -M main
   git remote add origin https://github.com/TU_USUARIO/asistente-dtp.git
   git push -u origin main
   ```
   La carpeta `modelos/` está en `.gitignore`: los modelos se generan en Colab (el `.keras` pesa ~95 MB, al borde del límite de 100 MB por archivo de GitHub).

### B. Backend en Google Colab + Cloudflare Tunnel
1. Abre `despliegue_colab.ipynb` en Colab (*Archivo → Abrir notebook → GitHub*, pega la URL del repo). Activa **GPU T4**.
2. En la celda 1 cambia `REPO_URL` por tu repositorio y ejecuta todas las celdas en orden:
   - instala dependencias → `python entrenar_y_guardar.py` → lanza `api_flask.py` en segundo plano y espera a `/health`;
   - descarga `cloudflared` y ejecuta `./cloudflared tunnel --url http://localhost:5000 --no-autoupdate`;
   - imprime la **URL pública** `https://xxxx.trycloudflare.com`.
3. Comprueba en el navegador `https://xxxx.trycloudflare.com/health` (debe mostrar `"estado": "ok"`).
4. La celda 6 corre `pruebas_funcionales.py` contra la URL pública y genera las evidencias.

Equivalente manual en cualquier celda de Colab:
```python
!pip install -q -r requirements.txt && python entrenar_y_guardar.py
import subprocess; api = subprocess.Popen(["python", "api_flask.py"])
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
!nohup ./cloudflared tunnel --url http://localhost:5000 --no-autoupdate > tunel.out 2>&1 &
!sleep 8 && grep -o 'https://[a-z0-9-]*\.trycloudflare\.com' tunel.out
```

> ⚠️ El *Quick Tunnel* es gratuito y sin cuenta, pero la URL **cambia** cada vez que se reinicia, y el backend vive mientras la sesión de Colab esté activa. Para la demo, mantén la pestaña de Colab abierta.

### C. Frontend en Streamlit Community Cloud
1. Entra a [share.streamlit.io](https://share.streamlit.io) con tu cuenta de GitHub → **Create app → Deploy a public app from GitHub**.
2. Repository: `TU_USUARIO/asistente-dtp` · Branch: `main` · **Main file path: `frontend/app_streamlit.py`**.
3. *Advanced settings → Secrets*, pega:
   ```toml
   API_URL = "https://xxxx.trycloudflare.com"
   ```
4. **Deploy**. Obtendrás la URL pública `https://<tu-app>.streamlit.app`.
5. Si la URL del túnel cambia: actualiza el secret (*App → Settings → Secrets*) o pégala directamente en el campo **“URL del backend”** de la barra lateral y pulsa **Probar conexión**.

---

## Contrato de la API

`POST /asistente` — `multipart/form-data` (campos `texto`, `estado`, `historial`; archivo `imagen`) o JSON:

```json
{"texto": "¿Qué hago en el paso 2?", "imagen_base64": "<opcional>", "estado": {}, "historial": []}
```

Respuesta 200 (resumida):

```json
{
  "ok": true,
  "respuesta": "**Paso 2 – Captura de detalle:** …",
  "intencion": "consultar_paso", "confianza_texto": 0.97,
  "entidades": {"paso": ["paso 2"]},
  "clase_imagen": null, "confianza_imagen": null,
  "accion_agente": "responder_guia",
  "estado_actualizado": {"turno": 2, "fallbacks_consecutivos": 0, "ultimo_paso": "paso 2", "...": "..."},
  "notas_de_alerta": [],
  "detalle": {"regla_aplicada": "R8_respuesta_guiada", "top_intenciones": ["..."], "tiempo_ms": 9.1}
}
```

Errores: `400` entrada inválida (texto vacío, base64 o imagen inválidos, JSON mal formado) · `413` carga > 10 MB · `503` modelos no cargados · `500` error interno controlado. Todos con `{"ok": false, "error": {"codigo", "mensaje"}, "request_id"}`.

**Monitoreo:** `GET /health` (estado de modelos), `GET /metricas` (peticiones, errores 4xx/5xx, latencia, acciones e intenciones), log en `api_dtp.log` y cabeceras `X-Request-ID` / `X-Tiempo-ms`.

---

## Limitaciones y consideraciones éticas
- Dataset visual sintético: con capturas reales puede haber *domain shift*; se requiere autorización (NDA) y *fine-tuning*.
- No subir capturas con datos personales o confidenciales; las imágenes se procesan en memoria y no se guardan.
- El asistente orienta, no sustituye al DTP oficial ni al supervisor; los folios de escalamiento son simulados.
- Transparencia: la interfaz muestra intención, confianza, entidades, decisión y regla aplicada.

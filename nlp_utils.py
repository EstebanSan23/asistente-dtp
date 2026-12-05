"""
nlp_utils.py
============
Módulo COMPARTIDO de preprocesamiento NLP.

¿Por qué existe este archivo?
-----------------------------
El Pipeline de scikit-learn usa `TfidfVectorizer(preprocessor=preprocesar_texto)`. Cuando joblib
serializa el pipeline, NO guarda el código de la función: guarda solo una referencia
"módulo.nombre_función". Si la función se define dentro de un notebook o del script de entrenamiento,
la referencia queda como `__main__.preprocesar_texto` y la API de Flask falla al cargar el modelo con:

    AttributeError: Can't get attribute 'preprocesar_texto' on <module '__main__'>

Al definir TODAS las funciones aquí, la referencia queda como `nlp_utils.preprocesar_texto`, y cualquier
proceso (entrenamiento, Flask, pruebas) que pueda importar `nlp_utils` puede cargar el modelo sin problemas.

Técnicas implementadas (las 4 obligatorias):
    (a) Tokenización         -> RegexpTokenizer(r"\\w+")
    (b) Normalización        -> minúsculas, sin acentos (NFD), sin símbolos, separa "paso1" -> "paso 1"
    (c) Eliminación stopwords -> NLTK español, conservando "no" y "sin" (la negación es informativa)
    (d) Stemming             -> SnowballStemmer("spanish")
"""
from __future__ import annotations

import random
import re
import unicodedata
import warnings

import nltk
from nltk.stem.snowball import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline

SEMILLA = 42

# ---------------------------------------------------------------------------------------------
# Recursos de NLTK
# ---------------------------------------------------------------------------------------------
tokenizador = RegexpTokenizer(r"\w+")
stemmer = SnowballStemmer("spanish")

# Respaldo mínimo por si el equipo no tiene internet para descargar el corpus de NLTK.
# IMPORTANTE: entrenamiento y API deben usar la MISMA lista; en Colab siempre se usa la de NLTK.
_STOPWORDS_RESPALDO = {
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para", "con",
    "una", "su", "al", "lo", "como", "mas", "pero", "sus", "le", "ya", "o", "este", "si", "porque",
    "esta", "entre", "cuando", "muy", "sobre", "tambien", "me", "hasta", "hay", "donde", "quien",
    "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni", "contra", "otros", "ese", "eso",
    "ante", "ellos", "e", "esto", "mi", "antes", "algunos", "que", "unos", "yo", "otro", "otras",
    "otra", "el", "tanto", "esa", "estos", "mucho", "quienes", "nada", "muchos", "cual", "poco",
    "ella", "estar", "estas", "algunas", "algo", "nosotros", "mis", "tu", "te", "ti", "tus", "ellas",
    "os", "mio", "mia", "tuyo", "tuya", "suyo", "suya", "nuestro", "nuestra", "vuestro", "esos",
    "esas", "estoy", "estas", "esta", "estamos", "estan", "he", "has", "ha", "hemos", "han", "soy",
    "eres", "es", "somos", "son", "fue", "era", "tengo", "tiene", "tienen",
}


def _cargar_stopwords_nltk() -> list[str]:
    """Obtiene las stopwords en español de NLTK; si no están, intenta descargarlas."""
    from nltk.corpus import stopwords

    try:
        return stopwords.words("spanish")
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            return stopwords.words("spanish")
        except Exception:  # sin internet
            warnings.warn("No se pudo descargar el corpus 'stopwords' de NLTK; se usa una lista de respaldo.")
            return sorted(_STOPWORDS_RESPALDO)


# ---------------------------------------------------------------------------------------------
# Técnicas de preprocesamiento
# ---------------------------------------------------------------------------------------------
def normalizar_texto(texto: str) -> str:
    """(b) Normalización: minúsculas, sin acentos y sin caracteres especiales."""
    texto = str(texto).lower()
    texto = unicodedata.normalize("NFD", texto)                            # separa letra + acento
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")   # elimina el acento
    texto = re.sub(r"[^a-z0-9\s]", " ", texto)                             # quita símbolos/puntuación
    texto = re.sub(r"([a-z])(\d)", r"\1 \2", texto)                        # paso1 -> paso 1
    texto = re.sub(r"(\d)([a-z])", r"\1 \2", texto)
    return re.sub(r"\s+", " ", texto).strip()


# (c) Stopwords normalizadas (sin acentos) para que coincidan con el texto ya normalizado.
#     Se conservan "no" y "sin" porque la negación cambia el sentido ("no aparece en el manual").
STOPWORDS_ES = {normalizar_texto(w) for w in _cargar_stopwords_nltk()} - {"no", "sin"}


def tokenizar(texto_normalizado: str) -> list[str]:
    """(a) Tokenización con RegexpTokenizer."""
    return tokenizador.tokenize(texto_normalizado)


def quitar_stopwords(tokens: list[str]) -> list[str]:
    """(c) Eliminación de stopwords."""
    return [t for t in tokens if t not in STOPWORDS_ES]


def aplicar_stemming(tokens: list[str]) -> list[str]:
    """(d) Stemming con SnowballStemmer('spanish')."""
    return [stemmer.stem(t) for t in tokens]


def preprocesar_texto(texto: str) -> str:
    """Pipeline completo. Devuelve una cadena de stems separados por espacio (lista para TF-IDF).

    Esta es la función que se pasa como `preprocessor=` al TfidfVectorizer. Debe vivir en este módulo
    (no en __main__) para que joblib pueda volver a encontrarla al cargar el modelo.
    """
    return " ".join(aplicar_stemming(quitar_stopwords(tokenizar(normalizar_texto(texto)))))


def explicar_preprocesamiento(texto: str) -> dict:
    """Devuelve cada etapa del pipeline (útil para depurar y para la documentación)."""
    norm = normalizar_texto(texto)
    toks = tokenizar(norm)
    sin_sw = quitar_stopwords(toks)
    return {"original": texto, "normalizado": norm, "tokens": toks,
            "sin_stopwords": sin_sw, "stems": aplicar_stemming(sin_sw)}


# ---------------------------------------------------------------------------------------------
# Aumento de datos (faltas de ortografía) – solo se aplica al conjunto de entrenamiento
# ---------------------------------------------------------------------------------------------
def agregar_ruido_ortografico(texto: str, rng: random.Random) -> str:
    """Introduce errores típicos: letra duplicada, omitida, intercambiada, confusión c/s, b/v o 'que' abreviado."""
    nuevas = []
    for palabra in texto.split():
        if palabra == "que" and rng.random() < 0.4:
            palabra = rng.choice(["q", "ke", "k"])
        elif len(palabra) > 3 and rng.random() < 0.35:
            i = rng.randrange(1, len(palabra) - 1)
            tipo = rng.choice(["duplicar", "omitir", "intercambiar", "sustituir"])
            if tipo == "duplicar":
                palabra = palabra[:i] + palabra[i] + palabra[i:]
            elif tipo == "omitir":
                palabra = palabra[:i] + palabra[i + 1:]
            elif tipo == "intercambiar":
                palabra = palabra[:i] + palabra[i + 1] + palabra[i] + palabra[i + 2:]
            else:
                for a, b in [("c", "s"), ("s", "c"), ("v", "b"), ("b", "v")]:
                    if a in palabra:
                        palabra = palabra.replace(a, b, 1)
                        break
        nuevas.append(palabra)
    return " ".join(nuevas)


# ---------------------------------------------------------------------------------------------
# Construcción del pipeline TF-IDF + clasificador
# ---------------------------------------------------------------------------------------------
def crear_vectorizador() -> FeatureUnion:
    """TF-IDF híbrido: n-gramas de palabras (stems 1-2) + n-gramas de caracteres (2-4) tolerantes a erratas."""
    return FeatureUnion([
        ("palabras", TfidfVectorizer(preprocessor=preprocesar_texto, token_pattern=r"\S+",
                                     ngram_range=(1, 2), sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(preprocessor=preprocesar_texto, analyzer="char_wb",
                                       ngram_range=(2, 4), sublinear_tf=True)),
    ])


def crear_pipeline(clasificador) -> Pipeline:
    return Pipeline([("tfidf", crear_vectorizador()), ("clf", clasificador)])


def crear_svm():
    """LinearSVC calibrado (CalibratedClassifierCV) para obtener probabilidades = nivel de confianza."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import LinearSVC

    return CalibratedClassifierCV(LinearSVC(C=1.0, random_state=SEMILLA), cv=3)

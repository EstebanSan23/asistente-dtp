#!/usr/bin/env python3
"""
entrenar_y_guardar.py
=====================
Entrena los dos modelos del asistente y los guarda en `modelos/`:

    modelos/modelo_texto.joblib      Pipeline(FeatureUnion TF-IDF palabras+caracteres → LinearSVC calibrado)
    modelos/modelo_resnet50.keras    ResNet50 (ImageNet, congelada) + GAP + Dropout + Dense(64) + Dense(4)
    modelos/clases.json              clases, umbrales, tamaño de imagen, versiones de librerías
    modelos/metricas.json            métricas de evaluación (evidencias para el documento técnico)

Uso:
    python entrenar_y_guardar.py                    # texto + imagen
    python entrenar_y_guardar.py --solo-texto       # rápido, sin TensorFlow
    python entrenar_y_guardar.py --epocas 10 --n-imagenes 100

IMPORTANTE: ejecutar en el MISMO entorno (mismas versiones de scikit-learn / TensorFlow) donde correrá la API.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB

# Las funciones de preprocesamiento se importan de un MÓDULO (no se definen aquí), así el pickle
# guarda la referencia "nlp_utils.preprocesar_texto" y Flask puede cargar el modelo.
import nlp_utils
from base_conocimiento import UMBRAL_IMAGEN, UMBRAL_TEXTO
from dataset_texto import como_dataframe
from nlp_utils import SEMILLA, agregar_ruido_ortografico, crear_pipeline, crear_svm

CLASES_IMAGEN_ESPERADAS = ["confirmacion_ticket", "formulario_registro", "pantalla_error_sap", "portal_clientes"]


def fijar_semillas():
    random.seed(SEMILLA)
    np.random.seed(SEMILLA)


def metricas(y_true, y_pred):
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(precision_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_true, y_pred, average="macro", zero_division=0), 4),
    }


def aumentar(textos, etiquetas, copias=2):
    rng = random.Random(SEMILLA)
    ruidosas = [agregar_ruido_ortografico(t, rng) for t in textos for _ in range(copias)]
    etiq = [y for y in etiquetas for _ in range(copias)]
    return list(textos) + ruidosas, list(etiquetas) + etiq


# =================================================================================================
# 1. Modelo de texto
# =================================================================================================
def entrenar_texto(dir_salida: str) -> dict:
    print("\n" + "=" * 70 + "\n1) MODELO DE TEXTO (TF-IDF + SVM)\n" + "=" * 70)
    df = como_dataframe()
    print(f"Corpus: {len(df)} frases | {df['intencion'].nunique()} clases")

    X_tr, X_te, y_tr, y_te = train_test_split(df["texto"], df["intencion"], test_size=0.25,
                                              stratify=df["intencion"], random_state=SEMILLA)
    X_tr_aug, y_tr_aug = aumentar(X_tr, y_tr)
    print(f"Entrenamiento aumentado: {len(X_tr_aug)} | Prueba (sin aumentar): {len(X_te)}")

    resultados = {}
    for nombre, clf in [("svm", crear_svm()), ("naive_bayes", MultinomialNB(alpha=0.5))]:
        modelo = crear_pipeline(clf).fit(X_tr_aug, y_tr_aug)
        resultados[nombre] = metricas(y_te, modelo.predict(X_te))
        if nombre == "svm":
            modelo_eval = modelo
    print(pd.DataFrame(resultados).T.to_string())

    etiquetas = sorted(df["intencion"].unique())
    pred = modelo_eval.predict(X_te)
    print("\nReporte SVM:\n" + classification_report(y_te, pred, labels=etiquetas, zero_division=0))

    # Robustez ortográfica
    rng = random.Random(7)
    acc_ruido = accuracy_score(y_te, modelo_eval.predict([agregar_ruido_ortografico(t, rng) for t in X_te]))
    # Validación cruzada
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    cv_scores = cross_val_score(crear_pipeline(crear_svm()), df["texto"], df["intencion"], cv=cv)
    print(f"Accuracy con erratas: {acc_ruido:.3f} | CV 5-fold: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

    # Modelo FINAL de producción: se reentrena con TODO el corpus (aumentado) tras la evaluación
    X_all, y_all = aumentar(df["texto"], df["intencion"])
    modelo_final = crear_pipeline(crear_svm()).fit(X_all, y_all)

    ruta = os.path.join(dir_salida, "modelo_texto.joblib")
    joblib.dump(modelo_final, ruta)

    # Verificación de serialización: la función preprocesadora debe estar referenciada desde nlp_utils
    prep = modelo_final.named_steps["tfidf"].transformer_list[0][1].preprocessor
    assert prep.__module__ == "nlp_utils", f"preprocessor definido en {prep.__module__}, debe ser nlp_utils"
    recargado = joblib.load(ruta)
    assert list(recargado.predict(["que hago en el paso 2"])) == list(modelo_final.predict(["que hago en el paso 2"]))
    print(f"✅ Guardado y verificado: {ruta}")

    return {
        "comparacion_test": resultados,
        "accuracy_con_erratas": round(acc_ruido, 4),
        "cv_5fold_media": round(float(cv_scores.mean()), 4),
        "cv_5fold_std": round(float(cv_scores.std()), 4),
        "matriz_confusion": {"etiquetas": etiquetas,
                             "valores": confusion_matrix(y_te, pred, labels=etiquetas).tolist()},
        "clases": list(modelo_final.classes_),
        "n_entrenamiento_final": len(X_all),
    }


# =================================================================================================
# 2. Modelo visual
# =================================================================================================
def entrenar_imagen(dir_salida: str, n_imagenes: int, epocas: int, dir_dataset: str, dir_ejemplos: str | None) -> dict:
    print("\n" + "=" * 70 + "\n2) MODELO VISUAL (ResNet50 + Transfer Learning)\n" + "=" * 70)
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    from generar_dataset_dtp import generar_dataset

    tf.keras.utils.set_random_seed(SEMILLA)
    print("TensorFlow:", tf.__version__, "| GPU:", tf.config.list_physical_devices("GPU"))
    generar_dataset(dir_dataset, n_imagenes, SEMILLA)

    img_size, batch = (224, 224), 16

    def cargar(split, shuffle):
        return tf.keras.utils.image_dataset_from_directory(
            os.path.join(dir_dataset, split), labels="inferred", label_mode="categorical",
            image_size=img_size, batch_size=batch, shuffle=shuffle, seed=SEMILLA)

    train_raw, val_raw, test_raw = cargar("train", True), cargar("val", False), cargar("test", False)
    clases = train_raw.class_names
    assert clases == CLASES_IMAGEN_ESPERADAS, clases

    prep = tf.keras.applications.resnet50.preprocess_input

    def preparar(ds):
        return ds.map(lambda x, y: (prep(x), y), num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)

    train_ds, val_ds, test_ds = preparar(train_raw), preparar(val_raw), preparar(test_raw)

    try:
        base = tf.keras.applications.ResNet50(weights="imagenet", include_top=False, input_shape=img_size + (3,))
        base.trainable = False
        pesos = "imagenet"
    except Exception as e:  # sin internet
        print("⚠️ No se pudieron descargar los pesos de ImageNet:", e)
        base = tf.keras.applications.ResNet50(weights=None, include_top=False, input_shape=img_size + (3,))
        pesos = "aleatorios"

    entrada = keras.Input(shape=img_size + (3,))
    x = keras.Sequential([layers.RandomZoom(0.1), layers.RandomTranslation(0.05, 0.05)], name="aumento_datos")(entrada)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    salida = layers.Dense(len(clases), activation="softmax")(x)
    modelo = keras.Model(entrada, salida, name="resnet50_dtp")
    modelo.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    hist = modelo.fit(train_ds, validation_data=val_ds, epochs=epocas, verbose=2,
                      callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                               restore_best_weights=True)])

    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_raw])
    y_pred = np.argmax(modelo.predict(test_ds, verbose=0), axis=1)
    m = metricas(y_true, y_pred)
    print("Métricas en prueba:", m)
    print(classification_report(y_true, y_pred, target_names=clases, zero_division=0))

    ruta = os.path.join(dir_salida, "modelo_resnet50.keras")
    modelo.save(ruta)
    tf.keras.models.load_model(ruta, compile=False)  # verificación de carga
    print(f"✅ Guardado y verificado: {ruta}")

    # Capturas de ejemplo (del conjunto de PRUEBA) para la demo en Streamlit
    if dir_ejemplos:
        os.makedirs(dir_ejemplos, exist_ok=True)
        for clase in clases:
            carpeta = os.path.join(dir_dataset, "test", clase)
            for archivo in sorted(os.listdir(carpeta))[:2]:
                shutil.copy(os.path.join(carpeta, archivo), os.path.join(dir_ejemplos, archivo))
        print(f"🖼️ Capturas de ejemplo copiadas a {dir_ejemplos}/")

    return {
        "clases": clases, "pesos_base": pesos, "epocas_entrenadas": len(hist.history["loss"]),
        "test": m, "n_test": int(len(y_true)),
        "matriz_confusion": confusion_matrix(y_true, y_pred, labels=range(len(clases))).tolist(),
        "historial": {k: [round(float(v), 4) for v in vals] for k, vals in hist.history.items()},
        "tensorflow": tf.__version__,
    }


# =================================================================================================
def main():
    ap = argparse.ArgumentParser(description="Entrena y guarda los modelos del asistente DTP")
    ap.add_argument("--salida", default="modelos")
    ap.add_argument("--solo-texto", action="store_true")
    ap.add_argument("--solo-imagen", action="store_true")
    ap.add_argument("--n-imagenes", type=int, default=100, help="imágenes sintéticas por clase")
    ap.add_argument("--epocas", type=int, default=10)
    ap.add_argument("--dataset", default="dataset_dtp")
    ap.add_argument("--ejemplos", default="", help="carpeta donde copiar capturas de prueba para la demo (vacío = no copiar)")
    args = ap.parse_args()

    fijar_semillas()
    os.makedirs(args.salida, exist_ok=True)
    ruta_meta = os.path.join(args.salida, "clases.json")
    ruta_metricas = os.path.join(args.salida, "metricas.json")
    meta = json.load(open(ruta_meta, encoding="utf-8")) if os.path.exists(ruta_meta) else {}
    met = json.load(open(ruta_metricas, encoding="utf-8")) if os.path.exists(ruta_metricas) else {}

    if not args.solo_imagen:
        met["texto"] = entrenar_texto(args.salida)
        meta["clases_texto"] = met["texto"]["clases"]
    if not args.solo_texto:
        met["imagen"] = entrenar_imagen(args.salida, args.n_imagenes, args.epocas, args.dataset, args.ejemplos or None)
        meta["clases_imagen"] = met["imagen"]["clases"]

    meta.setdefault("clases_imagen", CLASES_IMAGEN_ESPERADAS)
    meta.update({
        "umbral_texto": UMBRAL_TEXTO, "umbral_imagen": UMBRAL_IMAGEN, "img_size": 224,
        "fecha_entrenamiento": datetime.now().isoformat(timespec="seconds"),
        "versiones": {**meta.get("versiones", {}), "python": sys.version.split()[0],
                      "scikit-learn": sklearn.__version__, "nltk": nlp_utils.nltk.__version__,
                      **({"tensorflow": met["imagen"]["tensorflow"]} if "imagen" in met and not args.solo_texto else {})},
    })
    with open(ruta_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    with open(ruta_metricas, "w", encoding="utf-8") as f:
        json.dump(met, f, ensure_ascii=False, indent=2)
    print(f"\n✅ Metadatos: {ruta_meta}\n✅ Métricas : {ruta_metricas}\nListo. Ahora ejecuta: python api_flask.py")


if __name__ == "__main__":
    main()

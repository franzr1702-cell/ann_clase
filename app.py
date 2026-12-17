"""
Aplicación Streamlit: reconocimiento de dígitos manuscritos (MNIST).

Usa el modelo ANN entrenado en el cuaderno `cuaderno_2_ann.ipynb`:
    Dense(20, relu, input_shape=(784,)) -> Dense(10, softmax)
con el mismo preprocesado que en el entrenamiento:
    imagen 28x28 en escala de grises, aplanada a 784, escalada a [-0.5, 0.5].
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from tensorflow import keras

MODEL_PATH = Path(__file__).parent / "modelMNIST.h5"

st.set_page_config(page_title="Digits MNIST App", page_icon="🔢", layout="centered")


@st.cache_resource
def cargar_modelo():
    # compile=False: solo necesitamos predecir, no reentrenar
    return keras.models.load_model(MODEL_PATH, compile=False)


def preprocesar(imagen: Image.Image) -> np.ndarray:
    """Convierte una imagen cualquiera al formato MNIST (28x28, dígito blanco sobre fondo negro)."""
    imagen = ImageOps.exif_transpose(imagen).convert("L")  # escala de grises
    arr = np.asarray(imagen, dtype=np.float32)

    # MNIST tiene el dígito blanco sobre fondo negro: si el fondo es claro, invertimos
    if np.median(arr) > 127:
        arr = 255.0 - arr

    # Eliminar el fondo / ruido y normalizar el contraste
    arr = np.clip(arr - np.median(arr), 0, None)
    if arr.max() == 0:
        return np.zeros((28, 28), dtype=np.float32)
    arr[arr < 0.2 * arr.max()] = 0
    arr = arr / arr.max() * 255.0

    # Recortar al recuadro que contiene el dígito
    filas, cols = np.nonzero(arr)
    arr = arr[filas.min(): filas.max() + 1, cols.min(): cols.max() + 1]

    # Escalar a 20x20 manteniendo la proporción (como en MNIST)
    h, w = arr.shape
    escala = 20.0 / max(h, w)
    nh, nw = max(1, round(h * escala)), max(1, round(w * escala))
    digito = Image.fromarray(arr.astype(np.uint8)).resize((nw, nh), Image.LANCZOS)

    # Pegar en un lienzo 28x28 negro
    lienzo = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - nh) // 2, (28 - nw) // 2
    lienzo[top: top + nh, left: left + nw] = np.asarray(digito, dtype=np.float32)

    # Centrar por centro de masa (como en MNIST)
    total = lienzo.sum()
    if total > 0:
        idx = np.arange(28)
        cy = (lienzo.sum(axis=1) * idx).sum() / total
        cx = (lienzo.sum(axis=0) * idx).sum() / total
        lienzo = np.roll(lienzo, int(round(14 - cy)), axis=0)
        lienzo = np.roll(lienzo, int(round(14 - cx)), axis=1)

    return lienzo


def predecir(modelo, img28: np.ndarray) -> np.ndarray:
    # Mismo escalado que en el cuaderno: (x / 255) - 0.5
    x = img28.astype("float32") / 255.0 - 0.5
    # Forma de entrada del modelo: (None, 784)
    x = x.reshape((1,) + tuple(modelo.input_shape[1:]))
    return modelo.predict(x, verbose=0)[0]


def grafica_confianzas(probs: np.ndarray):
    pred = int(np.argmax(probs))
    colores = ["#d62728" if i == pred else "#1f77b4" for i in range(10)]

    fig, ax = plt.subplots(figsize=(8, 4))
    barras = ax.bar(range(10), probs * 100, color=colores)
    ax.set_xticks(range(10))
    ax.set_xlabel("Dígito")
    ax.set_ylabel("Confianza (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Confianza del modelo para cada dígito")
    for barra, p in zip(barras, probs):
        ax.text(barra.get_x() + barra.get_width() / 2, barra.get_height() + 1,
                f"{p * 100:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


# ----------------------------- Interfaz -----------------------------
st.title("🔢 Reconocimiento de dígitos MNIST")
st.write(
    "Sube una imagen de un dígito manuscrito (0-9) y la red neuronal entrenada "
    "con el dataset MNIST mostrará la confianza para cada dígito."
)

if not MODEL_PATH.exists():
    st.error(f"No se encuentra el modelo `{MODEL_PATH.name}` junto a `app.py`.")
    st.stop()

modelo = cargar_modelo()

archivo = st.file_uploader("📤 Sube la imagen del dígito", type=["png", "jpg", "jpeg", "bmp", "webp"])

if archivo is not None:
    imagen = Image.open(archivo)
    img28 = preprocesar(imagen)
    probs = predecir(modelo, img28)
    pred = int(np.argmax(probs))

    col1, col2 = st.columns(2)
    with col1:
        st.image(imagen, caption="Imagen original", width=250)
    with col2:
        # Ampliamos la imagen 28x28 solo para visualizarla mejor
        vista = Image.fromarray(img28.astype(np.uint8)).resize((250, 250), Image.NEAREST)
        st.image(vista, caption="Entrada al modelo (28x28)", width=250)

    st.success(f"### Predicción: **{pred}**  ({probs[pred] * 100:.2f}% de confianza)")
    st.pyplot(grafica_confianzas(probs))
else:
    st.info("Sube una imagen para obtener la predicción.")

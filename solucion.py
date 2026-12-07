import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Rutas de entrada y salida ---------------------------------------------------

if "__file__" in globals():
    base_dir = os.path.dirname(os.path.abspath(__file__))
else:
    base_dir = os.getcwd()

input_dir = base_dir
output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)

videos = ["ruta_1.mp4", "ruta_2.mp4"]

# --- Parámetros ------------------------------------------------------------------

# Canny
CANNY_U1 = 0.2*255
CANNY_U2 = 0.6*255

# --- Funciones -------------------------------------------------------------------

# Como primer medida, obtenemos un frame para analizar como imagen individual
def leer_frame(nombre:str, n_frame:int=0):
    """
    Abre el video, informa sus propiedades y devuelve el frame n_frame (en BGR).
    """
    ruta = os.path.join(input_dir, nombre)
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se encontró el video en: {ruta}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{nombre}: {width}x{height}, {fps} fps, {n_frames} frames")

    # Leo frames uno por uno hasta llegar al pedido
    for i in range(n_frame + 1):
        ret, frame = cap.read()
        if not ret:
            cap.release()
            raise ValueError(f"No se pudo leer el frame {n_frame} de {nombre}")
    cap.release()
    return frame

# Visualizamos
for nombre in videos:
    frame = leer_frame(nombre, 0)
    plt.figure(), plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), plt.title(f"{nombre} - frame 0"), plt.axis('off')
    plt.show(block=False)

plt.show(block=False)

# Una vez obtenido el frame, utilizamos estrategias de detección de bordes
def preprocesar(frame:np.array):
    """
    Pasos: escala de grises --> suavizado Gaussiano --> bordes con Canny.

    Devuelve: imagen en gris, imagen suavizada y bordes (binaria).
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, (5,5), 0)
    bordes = cv2.Canny(blur, CANNY_U1, CANNY_U2)
    return gris, blur, bordes

# Visualizamos
for nombre in videos:
    frame = leer_frame(nombre, 0)
    gris, blur, bordes = preprocesar(frame)

    plt.figure()
    ax = plt.subplot(221); plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), plt.title("Frame original"), plt.axis('off')
    plt.subplot(222, sharex=ax, sharey=ax); plt.imshow(gris, cmap='gray'), plt.title("Escala de grises"), plt.axis('off')
    plt.subplot(223, sharex=ax, sharey=ax); plt.imshow(blur, cmap='gray'), plt.title("Gaussian Blur (5x5)"), plt.axis('off')
    plt.subplot(224, sharex=ax, sharey=ax); plt.imshow(bordes, cmap='gray'), plt.title(f"Canny - U1={CANNY_U1:.0f} | U2={CANNY_U2:.0f}"), plt.axis('off')
    plt.suptitle(f"{nombre} - Preprocesamiento")
    plt.show(block=False)

    print(f"{nombre}: píxeles de borde detectados = {np.sum(bordes > 0)}")

# Seleccionamos puntos fijos en la imagen y generamos un trapecio para delimitar el camino
def crear_mascara_roi(H:int, W:int):
    """
    Crea la máscara de la región de interés (trapecio delante del auto).
    Como la cámara está fija, la ROI es la misma para todos los frames.

    Devuelve: la máscara y la coordenada y del lado superior del trapecio.
    """
    y_sup = int(0.61*H)
    vertices = np.array([[(int(0.10*W), H),            # inf-izq
                          (int(0.46*W), y_sup),        # sup-izq
                          (int(0.54*W), y_sup),        # sup-der
                          (int(0.96*W), H)]],          # inf-der
                        dtype=np.int32)
    mascara = np.zeros((H, W), dtype=np.uint8)
    cv2.fillPoly(mascara, vertices, 255)
    return mascara, y_sup

# Visualizamos
for nombre in videos:
    frame = leer_frame(nombre, 0)
    H, W = frame.shape[:2]              # Descarto los canales (BGR = 3)
    _, _, bordes = preprocesar(frame)

    mascara, y_sup = crear_mascara_roi(H, W)
    frame_roi = cv2.bitwise_and(frame, frame, mask=mascara)
    bordes_roi = cv2.bitwise_and(bordes, mascara)

    plt.figure()
    ax = plt.subplot(221); plt.imshow(bordes, cmap='gray'), plt.title("Canny (imagen completa)"), plt.axis('off')
    plt.subplot(222, sharex=ax, sharey=ax); plt.imshow(mascara, cmap='gray'), plt.title("Máscara ROI (fillPoly)"), plt.axis('off')
    plt.subplot(223, sharex=ax, sharey=ax); plt.imshow(cv2.cvtColor(frame_roi, cv2.COLOR_BGR2RGB)), plt.title("Frame dentro de la ROI"), plt.axis('off')
    plt.subplot(224, sharex=ax, sharey=ax); plt.imshow(bordes_roi, cmap='gray'), plt.title("Canny dentro de la ROI"), plt.axis('off')
    plt.suptitle(f"{nombre} - Región de interés")
    plt.show(block=False)

    print(f"{nombre}: lado superior de la ROI en y = {y_sup}")
    print(f"{nombre}: píxeles de borde antes de la ROI = {np.count_nonzero(bordes)} | después = {np.count_nonzero(bordes_roi)}")

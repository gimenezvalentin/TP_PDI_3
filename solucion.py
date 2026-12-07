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


# --- Funciones -------------------------------------------------------------------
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

plt.show()
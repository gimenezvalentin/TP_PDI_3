import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Rutas de entrada y salida ---------------------------------------------------

if "__file__" in globals():
    base_dir = os.path.dirname(os.path.abspath(__file__))
else:
    base_dir = os.getcwd()

input_dir = os.path.join(base_dir, "input")
output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)

videos = ["ruta_1.mp4", "ruta_2.mp4"]

# --- Parámetros ------------------------------------------------------------------

# Canny
CANNY_U1 = 0.2*255
CANNY_U2 = 0.6*255

# Hough probabilístico
HOUGH_RHO = 1
HOUGH_THETA = np.pi/180
HOUGH_UMBRAL = 20           # votos mínimos
HOUGH_MIN_LONG = 20         # longitud mínima de un segmento
HOUGH_MAX_GAP = 100         # distancia máxima para unir puntos de una misma línea (une las líneas punteadas)

# Pendiente mínima (en valor absoluto) para que un segmento se considere parte del carril
PENDIENTE_MIN = 0.5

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

# Deteccion con Hough
def detectar_segmentos(frame:np.array, mascara:np.array):
    """
    Pasos: preprocesamiento (gris + blur + Canny) --> se queda con los bordes
    dentro de la ROI --> segmentos con Hough probabilístico.

    Devuelve: los segmentos (N,4) o None, y un diccionario 'etapas' con las imágenes intermedias.
    """
    gris, blur, bordes = preprocesar(frame)
    bordes_roi = cv2.bitwise_and(bordes, mascara)
    lineas = cv2.HoughLinesP(bordes_roi, HOUGH_RHO, HOUGH_THETA, HOUGH_UMBRAL, np.array([]),
                             minLineLength=HOUGH_MIN_LONG, maxLineGap=HOUGH_MAX_GAP)
    if lineas is not None:                  # VER SI LO SACAMOS A ESTO
        lineas = lineas.reshape(-1, 4)      # según la versión de OpenCV la salida es (N,1,4) o (N,4) --> la llevo a (N,4)
                                            
        
    etapas = {
        "gris": gris,
        "blur": blur,
        "bordes": bordes,
        "bordes_roi": bordes_roi
    }
    return lineas, etapas

# Visualizamos
for nombre in videos:
    frame = leer_frame(nombre, 0)
    H, W = frame.shape[:2]          # Descarto los canales (BGR = 3)
    mascara, y_sup = crear_mascara_roi(H, W)
    lineas, etapas = detectar_segmentos(frame, mascara)

    img_hough = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    n_seg = 0 if lineas is None else len(lineas)
    for i in range(n_seg):
        x1, y1, x2, y2 = lineas[i]
        cv2.line(img_hough, (x1, y1), (x2, y2), (0,255,0), 3)
        print(f"{nombre} | Segmento {i+1:02d}/{n_seg}:  ({x1:4d},{y1:4d}) - ({x2:4d},{y2:4d})")

    plt.figure()
    ax = plt.subplot(121); plt.imshow(etapas["bordes_roi"], cmap='gray'), plt.title("Canny dentro de la ROI"), plt.axis('off')
    plt.subplot(122, sharex=ax, sharey=ax); plt.imshow(img_hough), plt.title(f"HoughLinesP ({n_seg} segmentos)"), plt.axis('off')
    plt.suptitle(f"{nombre} - Detección de segmentos")
    plt.show(block=False)   


def separar_izq_der(lineas:np.array, W:int):
    """
    Clasifica cada segmento según su pendiente m = (y2-y1)/(x2-x1).
    En la imagen el eje y crece hacia abajo, por eso:
        - línea izquierda del carril --> m < 0 y está en la mitad izquierda
        - línea derecha del carril   --> m > 0 y está en la mitad derecha
    Se descartan los segmentos casi horizontales (|m| < PENDIENTE_MIN) y los verticales.

    Devuelve: dos listas con los (m, b) de cada segmento (y = m*x + b).
    """
    izq, der = [], []
    if lineas is None:
        return izq, der
    for i in range(len(lineas)):
        x1, y1, x2, y2 = lineas[i]
        if x1 == x2:
            continue
        m = (y2-y1) / (x2-x1)
        b = y1 - m*x1
        if abs(m) < PENDIENTE_MIN:
            continue
        if m < 0 and x1 < W/2 and x2 < W/2:
            izq.append((m, b))
        elif m > 0 and x1 > W/2 and x2 > W/2:
            der.append((m, b))
    return izq, der

# Visualizamos
for nombre in videos:
    frame = leer_frame(nombre, 0)
    H, W = frame.shape[:2]
    mascara, y_sup = crear_mascara_roi(H, W)
    lineas, _ = detectar_segmentos(frame, mascara)
    izq, der = separar_izq_der(lineas, W)
    n_seg = 0 if lineas is None else len(lineas)

    # Cada segmento se dibuja como la recta y = m*x + b que lo contiene (entre y=H e y=y_sup)
    img_rectas = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    for m, b in izq:
        cv2.line(img_rectas, (int((H-b)/m), H), (int((y_sup-b)/m), y_sup), (255,0,0), 2)    # rojo
    for m, b in der:
        cv2.line(img_rectas, (int((H-b)/m), H), (int((y_sup-b)/m), y_sup), (0,255,0), 2)    # verde

    plt.figure(), plt.imshow(img_rectas), plt.axis('off')
    plt.title(f"{nombre} - Izquierda (rojo): {len(izq)} | Derecha (verde): {len(der)} | Descartados: {n_seg-len(izq)-len(der)}")
    plt.show(block=False)

    print(f"\n{nombre}:")
    for m, b in izq:
        print(f"  Izquierda --> m = {m:7.3f} | b = {b:7.1f}")
    for m, b in der:
        print(f"  Derecha   --> m = {m:7.3f} | b = {b:7.1f}")

# Mejoramos las líneas
def linea_promedio(segmentos:list, y_inf:int, y_sup:int):
    """
    Promedia la pendiente y la ordenada de los segmentos de un lado y extrapola la
    recta entre y_inf (borde inferior de la imagen) e y_sup (borde superior de la ROI).

    Devuelve: (x1, y1, x2, y2) o None si no hay segmentos.
    """
    if len(segmentos) == 0:
        return None
    m, b = np.mean(segmentos, axis=0)
    x_inf = int((y_inf - b) / m)
    x_sup = int((y_sup - b) / m)
    return (x_inf, y_inf, x_sup, y_sup)


def dibujar_carril(frame:np.array, linea_izq, linea_der):
    """ Dibuja las dos líneas del carril en azul sobre el frame. """
    resultado = frame.copy()
    for linea in [linea_izq, linea_der]:
        if linea is not None:
            x1, y1, x2, y2 = linea
            cv2.line(resultado, (x1, y1), (x2, y2), (255,0,0), 8)
    return resultado

# Visualizamos la diferencia entre promediar o no
for nombre in videos:
    frame = leer_frame(nombre, 0)
    H, W = frame.shape[:2]
    mascara, y_sup = crear_mascara_roi(H, W)
    lineas, _ = detectar_segmentos(frame, mascara)
    izq, der = separar_izq_der(lineas, W)

    # Antes: todas las rectas individuales
    img_rectas = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    for m, b in izq:
        cv2.line(img_rectas, (int((H-b)/m), H), (int((y_sup-b)/m), y_sup), (255,0,0), 2)
    for m, b in der:
        cv2.line(img_rectas, (int((H-b)/m), H), (int((y_sup-b)/m), y_sup), (0,255,0), 2)

    # Después: una sola recta por lado, en azul
    linea_izq = linea_promedio(izq, H, y_sup)
    linea_der = linea_promedio(der, H, y_sup)

    resultado = dibujar_carril(frame, linea_izq, linea_der)

    plt.figure()
    ax = plt.subplot(121); plt.imshow(img_rectas), plt.title("Rectas individuales"), plt.axis('off')
    plt.subplot(122, sharex=ax, sharey=ax); plt.imshow(cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB)), plt.title("Carril detectado (promedio)"), plt.axis('off')
    plt.suptitle(f"{nombre} - Línea promedio por lado")
    plt.show(block=False)

    print(f"\n{nombre}:")
    if linea_izq is not None:
        m, b = np.mean(izq, axis=0)
        print(f"  Línea izquierda: m = {m:.3f}, b = {b:.1f} --> ({linea_izq[0]},{linea_izq[1]}) - ({linea_izq[2]},{linea_izq[3]})")
    if linea_der is not None:
        m, b = np.mean(der, axis=0)
        print(f"  Línea derecha:   m = {m:.3f}, b = {b:.1f} --> ({linea_der[0]},{linea_der[1]}) - ({linea_der[2]},{linea_der[3]})")

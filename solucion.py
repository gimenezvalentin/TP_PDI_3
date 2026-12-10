import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

# ---------------------------------------------------------------------------------
# --- TP3: Detección de carril ----------------------------------------------------
# ---------------------------------------------------------------------------------

# --- Rutas de entrada y salida ---------------------------------------------------
if "__file__" in globals():
    base_dir = os.path.dirname(os.path.abspath(__file__))
else:
    base_dir = os.getcwd()

input_dir = os.path.join(base_dir, "input")
output_dir = os.path.join(base_dir, "output")
os.makedirs(output_dir, exist_ok=True)

videos = ["ruta_1.mp4", "ruta_2.mp4"]

MOSTRAR_VIDEO = True        # True: muestra el video procesado mientras se graba ('q' para cortar)
FRAME_EJEMPLO = 0           # frame que se usa para mostrar las etapas con matplotlib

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

def preprocesar(frame:np.array):
    """
    Pasos: escala de grises --> suavizado Gaussiano --> bordes con Canny.

    Devuelve: imagen en gris, imagen suavizada y bordes (binaria).
    """
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gris, (5,5), 0)
    bordes = cv2.Canny(blur, CANNY_U1, CANNY_U2)
    return gris, blur, bordes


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
    if lineas is not None:
        lineas = lineas.reshape(-1, 4)      # según la versión de OpenCV la salida es (N,1,4) o (N,4) --> la llevo a (N,4)
    etapas = {
        "gris": gris,
        "blur": blur,
        "bordes": bordes,
        "bordes_roi": bordes_roi
    }
    return lineas, etapas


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
    for x1, y1, x2, y2 in lineas:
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


# --- Punto A: etapas del procesamiento sobre un frame de ejemplo -----------------

def mostrar_etapas(nombre:str, frame:np.array, mascara:np.array, y_sup:int):
    """
    Muestra cada etapa del procesamiento sobre un frame de ejemplo e imprime las rectas obtenidas.
    """
    H, W = frame.shape[:2]
    lineas, etapas = detectar_segmentos(frame, mascara)
    izq, der = separar_izq_der(lineas, W)
    linea_izq = linea_promedio(izq, H, y_sup)
    linea_der = linea_promedio(der, H, y_sup)

    # Segmentos de Hough en verde (antes de clasificar)
    img_hough = cv2.cvtColor(frame.copy(), cv2.COLOR_BGR2RGB)
    n_seg = 0 if lineas is None else len(lineas)
    for x1, y1, x2, y2 in lineas:
        cv2.line(img_hough, (x1, y1), (x2, y2), (0,255,0), 3)

    # ROI dibujada sobre la imagen
    img_roi = cv2.cvtColor(cv2.bitwise_and(frame, frame, mask=mascara), cv2.COLOR_BGR2RGB)

    plt.figure()
    ax = plt.subplot(231); plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), plt.title("Frame original"), plt.axis('off')
    plt.subplot(232, sharex=ax, sharey=ax); plt.imshow(etapas["blur"], cmap='gray'), plt.title("ETAPA 1: Gris + Gaussian Blur"), plt.axis('off')
    plt.subplot(233, sharex=ax, sharey=ax); plt.imshow(etapas["bordes"], cmap='gray'), plt.title("ETAPA 2: Canny"), plt.axis('off')
    plt.subplot(234, sharex=ax, sharey=ax); plt.imshow(img_roi), plt.title("ETAPA 3: ROI (fillPoly)"), plt.axis('off')
    plt.subplot(235, sharex=ax, sharey=ax); plt.imshow(etapas["bordes_roi"], cmap='gray'), plt.title("ETAPA 4: Canny dentro de la ROI"), plt.axis('off')
    plt.subplot(236, sharex=ax, sharey=ax); plt.imshow(img_hough), plt.title(f"ETAPA 5: HoughLinesP ({n_seg} segmentos)"), plt.axis('off')
    plt.suptitle(f"{nombre} - Etapas de la detección (frame {FRAME_EJEMPLO})")
    plt.show(block=False)

    # Resultado final
    resultado = dibujar_carril(frame, linea_izq, linea_der)
    plt.figure(), plt.imshow(cv2.cvtColor(resultado, cv2.COLOR_BGR2RGB)), plt.title(f"{nombre} - Carril detectado"), plt.axis('off')
    plt.show(block=False)

    print(f"\n--- {nombre} | frame {FRAME_EJEMPLO} ---")
    print(f"Segmentos detectados por Hough: {n_seg}")
    print(f"Segmentos línea izquierda: {len(izq)} | Segmentos línea derecha: {len(der)}")
    if linea_izq is not None:
        m, b = np.mean(izq, axis=0)
        print(f"Línea izquierda: m = {m:.3f}, b = {b:.1f} --> ({linea_izq[0]},{linea_izq[1]}) - ({linea_izq[2]},{linea_izq[3]})")
    if linea_der is not None:
        m, b = np.mean(der, axis=0)
        print(f"Línea derecha:   m = {m:.3f}, b = {b:.1f} --> ({linea_der[0]},{linea_der[1]}) - ({linea_der[2]},{linea_der[3]})")


# --- Punto B: procesar todo el video y guardarlo ---------------------------------

def procesar_video(nombre:str):
    ruta = os.path.join(input_dir, nombre)
    cap = cv2.VideoCapture(ruta)
    if not cap.isOpened():
        raise FileNotFoundError(f"No se encontró el video en: {ruta}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n=== {nombre}: {width}x{height}, {fps} fps, {n_frames} frames ===")

    mascara, y_sup = crear_mascara_roi(height, width)

    # Etapas sobre el frame de ejemplo
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME_EJEMPLO)
    ret, frame = cap.read()
    if ret:
        mostrar_etapas(nombre, frame, mascara, y_sup)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    ruta_salida = os.path.join(output_dir, nombre.replace(".mp4", "_carril.mp4"))
    out = cv2.VideoWriter(ruta_salida, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    ultima_izq, ultima_der = None, None      # se reutilizan si en un frame no se detecta un lado
    procesados, sin_izq, sin_der = 0, 0, 0

    while (cap.isOpened()):
        ret, frame = cap.read()
        if ret == True:
            # --- Procesamiento ---------------------------------------------
            lineas, _ = detectar_segmentos(frame, mascara)
            izq, der = separar_izq_der(lineas, width)
            linea_izq = linea_promedio(izq, height, y_sup)
            linea_der = linea_promedio(der, height, y_sup)

            if linea_izq is None:
                sin_izq += 1
                linea_izq = ultima_izq
            if linea_der is None:
                sin_der += 1
                linea_der = ultima_der
            ultima_izq, ultima_der = linea_izq, linea_der

            resultado = dibujar_carril(frame, linea_izq, linea_der)
            procesados += 1

            # --- Muestro por pantalla ------------
            if MOSTRAR_VIDEO:
                frame_show = cv2.resize(resultado, dsize=(int(width/1.5), int(height/1.5)))
                cv2.imshow(nombre, frame_show)
            # ---------------------------------------------------------------
            out.write(resultado)
            if MOSTRAR_VIDEO and cv2.waitKey(25) & 0xFF == ord('q'):
                break
        else:
            break

    cap.release()
    out.release()
    cv2.destroyAllWindows()

    print(f"Frames procesados: {procesados}")
    print(f"Frames sin línea izquierda detectada (se usó la anterior): {sin_izq}")
    print(f"Frames sin línea derecha detectada (se usó la anterior):   {sin_der}")
    print(f"Video guardado en: {ruta_salida}")


# --- Programa principal ----------------------------------------------------------
for nombre in videos:
    procesar_video(nombre)

plt.show()
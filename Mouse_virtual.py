import cv2
import numpy as np
import seguidor_manos as sm
import autopy 

anchocam, altocam = 640, 480#tamaño de la camara
cuadro = 100#zona para evitar movimientos bruscos
anchopanta, altopanta = autopy.screen.size()#tamaño de la pantalla
sua=5 #suavisamos el movimiento del mouse
pubix, pubiy = 0, 0
cubix, cubiy = 0, 0
#iniciamos la camara 
cap = cv2.VideoCapture(0)
cap.set(3, anchocam)    
cap.set(4, altocam)
#creamos el detector de manos
detector = sm.detectormanos(maxManos=1)
#bucle para obtener los frames
while True:
    ret, frame = cap.read()#leemos el frame de la camara
    frame = detector.encontrarmanos(frame)#encontramos las manos
    lista, bbox = detector.encontrarposicion(frame)#obtenemos la posicion de los puntos de la mano
    if len(lista) != 0: # si la mano esta presente en el frame 

        #coordenadas de los dedos indice y medio
        x1, y1 = lista[8][1:]
        x2, y2 = lista[12][1:]
        #lista de los dedos levantados
        dedos = detector.dedosarriba()
        #dibujamos el cuadro para limitar el movimiento del mouse
        cv2.rectangle(frame, (cuadro, cuadro), (anchocam - cuadro, altocam - cuadro), (0, 0, 0), 2)
        # movemos el mouse con el dedo indice
        if dedos[1] == 1 and dedos[2] == 0:
            #convertimos coordenadas de camara a pantalla 
            x3 = np.interp(x1, (cuadro, anchocam - cuadro), (0, anchopanta))
            y3 = np.interp(y1, (cuadro, altocam - cuadro), (0, altopanta))
            #suavisamos el movimiento del mouse
            cubix = pubix + (x3 - pubix) / sua
            cubiy = pubiy + (y3 - pubiy) / sua
            #movemos el mouse
            autopy.mouse.move(anchopanta - cubix, cubiy)
            cv2.circle(frame, (x1, y1), 10, (0, 0, 0), cv2.FILLED)
            pubix, pubiy = cubix, cubiy
        #click con los dedos indice y medio
        if dedos[1] == 1 and dedos[2] == 1:

        # Verificar que existan landmarks suficientes
            if len(lista) > 12:
                #calculamos la distancia entre los dedos 8 y 12
                longitud, frame, linea = detector.distancia(8, 12, frame)
                #si la distancia es corta hacemos click
                if longitud < 30:
                    cv2.circle(frame, (linea[4], linea[5]), 10, (0, 255, 0), cv2.FILLED)
                    autopy.mouse.click()

    cv2.imshow("Mouse", frame)
    k = cv2.waitKey(1)
    k = cv2.waitKey(1) & 0xFF
    if k == ord('q'):   # salir solo con Q
        break



cap.release()
cv2.destroyAllWindows()

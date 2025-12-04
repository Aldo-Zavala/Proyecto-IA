import math 
import cv2
import mediapipe as mp
import time 
class detectormanos():
    def __init__(self, mode=False, maxManos = 2, Confdeteccion = 0.5, Confsegui = 0.5 ):
        self.mode = mode #False para video, True para imagenes fijas
        self.maxManos = maxManos #maximo numero de manos a detectar
        self.Confdeteccion = Confdeteccion# condifianza minima de deteccion
        self.Confsegui = Confsegui# confianza minima de seguimiento

        # Inicializar mediapipe
        self.mpmanos = mp.solutions.hands
      
     # detectamos las manos de acuerdo a los parametros anteriores
        self.manos = self.mpmanos.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.maxManos,
            model_complexity=1,
            min_detection_confidence=self.Confdeteccion,
            min_tracking_confidence=self.Confsegui
        )
       
        self.dibujo = mp.solutions.drawing_utils#objeto que dibujara lo que queramos
        self.tip = [4, 8, 12, 16, 20]#puntas de los dedos 
        #4: pulgar, 8: indice, 12: medio, 16: anular, 20: meñique

    #hacemos una funcion para encontrar las manos y dibujarlas
    def encontrarmanos(self, frame, dibujar = True):
        imgcolor = cv2.cvtColor (frame, cv2.COLOR_BGR2RGB)#convertimos a RGB
        self.resultados = self.manos.process(imgcolor)# procesamos la imagen
        
        #si se detecta una mano 
        if self.resultados.multi_hand_landmarks:
            for mano in self.resultados.multi_hand_landmarks:
                if dibujar:
                    #dibujamos puntos y conexiones entre ellos
                    self.dibujo.draw_landmarks(frame, mano, self.mpmanos.HAND_CONNECTIONS)
        return frame
    #obtenemos las posiciones de los puntos (landmarks)
    def encontrarposicion(self, frame, ManoNum = 0, dibujar =  True):
        #creamos listas para guardar las posiciones
        xlista = []
        ylista = [] 
        bbox = []
        self.lista =[] 

        #si hay manos detectadas
        if self.resultados.multi_hand_landmarks:
            miMano = self.resultados.multi_hand_landmarks[ManoNum]

            #recorremos los 21 puntos de la mano
            for id, lm in enumerate (miMano.landmark):
                alto, ancho, c = frame.shape
                cx, cy = int(lm.x * ancho), int (lm.y * alto)

                xlista.append (cx)
                ylista.append (cy)
                self.lista.append([id, cx, cy])
                # y dibujamos un circulo en cada punto
                if dibujar:
                    cv2.circle(frame, (cx, cy), 5, (0, 0, 0), cv2.FILLED)
            
            #dibujamos un recuadro alrededor de la mano
            xmin, xmax = min(xlista), max(xlista)
            ymin, ymax = min(ylista), max(ylista)
            if dibujar:
                cv2.rectangle(frame, (xmin - 20, ymin - 20), (xmax + 20, ymax + 20), (0, 255, 0), 2)
        return self.lista, bbox
    
    #se verfica que dedos estan arriba
    def dedosarriba(self):
        dedos = []
        #pulgar
        if self.lista[self.tip[0]][1] > self.lista[self.tip[0] - 1][1]:
            dedos.append(1)
        else:
            dedos.append(0)
        #4 dedos
        for id in range(1, 5):
            if self.lista[self.tip[id]][2] < self.lista[self.tip[id] - 2][2]:
                dedos.append(1)
            else:
                dedos.append(0)
        return dedos
    
    #se calcula la distancia entre dos puntos de la mano
    def distancia(self, p1, p2, frame, dibujar = True, r = 15, t = 3):
        x1, y1 = self.lista[p1][1:]
        x2, y2 = self.lista[p2][1:]
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        #dibujamos lineas y circulos entre los puntos
        if dibujar:
            cv2.line(frame, (x1, y1), (x2, y2), (0, 0, 255), t)
            cv2.circle(frame, (x1, y1), r, (0, 0, 255), cv2.FILLED)
            cv2.circle(frame, (x2, y2), r, (0, 0, 255), cv2.FILLED)
            cv2.circle(frame, (cx, cy), r, (0, 0, 255), cv2.FILLED)

        length = math.hypot(x2 - x1, y2 - y1)
        return length, frame, [x1, y1, x2, y2, cx, cy]
    
#mandamos llamar a todas las funciones anteriores
def main():
    ptiempo = 0
    ctiempo = 0
    cap = cv2.VideoCapture(2)
    detector = detectormanos()
    #bucle para obtener los frames
    while True:
        ret, frame = cap.read()
        frame = detector.encontrarmanos(frame)
        lista, bbox = detector.encontrarposicion(frame)
        if len(lista) != 0:
            print (lista[4])

        #calculo de fps
        ctiempo = time.time()
        fps = 1 / (ctiempo - ptiempo)
        ptiempo = ctiempo
        
        cv2.putText(frame, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)
        cv2.imshow("manos", frame)
        k = cv2.waitKey(1)

        if k == 27:
            break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
    


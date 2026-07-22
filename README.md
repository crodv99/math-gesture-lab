# Math Gesture Lab

Aplicación local de escritorio para visualizar superficies matemáticas 3D y
experimentar con detección de manos. Esta primera versión permite manipular la
superficie con el mouse o mediante gestos y muestra landmarks de una mano.

## Requisitos

- Windows y Python 3.11
- Una cámara compatible con OpenCV
- Las dependencias de `requirements.txt`

## Instalación

Con el entorno Conda incluido:

```powershell
conda env create -f environment.yml
conda activate math-gesture
```

Si el entorno `math-gesture` ya existe:

```powershell
conda activate math-gesture
python -m pip install -r requirements.txt
```

## Uso

```powershell
python main.py
```

Escribe `z = f(x, y)` sin el prefijo `z =`. Puedes rotar la superficie
arrastrando con el botón izquierdo y acercar o alejar con la rueda del mouse.

Ejemplos:

- `sin(sqrt(x**2 + y**2))`
- `sin(x) * cos(y)`
- `exp(-(x**2 + y**2))`
- `x**2 - y**2`

Solo se admiten `x`, `y`, `pi`, `E`, operaciones aritméticas y las funciones
indicadas en la interfaz del proyecto. La entrada se valida antes de pasarla a
SymPy y nunca se ejecuta como código Python general.

### Controles gestuales

- **Palma abierta:** mueve la mano horizontal o verticalmente para rotar.
- **Pinza pulgar–índice:** abre o cierra la distancia para controlar el zoom.
- **Puño cerrado:** mantenlo aproximadamente 0,7 segundos para restablecer la
  vista.

Los gestos usan coordenadas normalizadas, suavizado temporal y una zona muerta
para reducir el temblor. El panel de cámara muestra el gesto reconocido.

## Pruebas y calidad

```powershell
pytest
ruff check .
```

## Problemas de cámara en Windows

- Cierra Teams, Zoom u otras aplicaciones que puedan tener la cámara ocupada.
- Habilita el acceso para aplicaciones de escritorio en **Configuración >
  Privacidad y seguridad > Cámara**.
- La aplicación intenta primero DirectShow (`CAP_DSHOW`) y luego el backend
  predeterminado de OpenCV.
- Si MediaPipe no inicia, comprueba que el entorno activo use Python 3.11 y que
  `mediapipe` esté instalado en ese mismo entorno.
- MediaPipe 0.10.35 o posterior usa la API Tasks y requiere
  `assets/hand_landmarker.task`. El repositorio incluye el modelo recomendado;
  si falta, descárgalo desde el enlace oficial indicado abajo.
- `opencv-python-headless` es suficiente porque los frames se muestran con Qt;
  la aplicación no utiliza `cv2.imshow`.

## Alcance actual

Se procesa una sola mano mediante `mediapipe.solutions.hands` o MediaPipe Tasks,
según la versión instalada. La clasificación utiliza relaciones geométricas
simples entre landmarks; todavía no es un modelo entrenado de reconocimiento de
gestos.

Modelo oficial para MediaPipe Tasks:
`https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`.

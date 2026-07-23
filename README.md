# Engilab by Uchitech

Aplicación local PySide6 para superficies matemáticas y experimentación
electromagnética 3D. Trabaja internamente en unidades SI, conserva la cámara y
los gestos básicos y permite manipular dos cargas simultáneamente con MediaPipe.

## Instalación y ejecución

```powershell
conda activate math-gesture
python main.py
```

Si necesitas crear el entorno:

```powershell
conda env create -f environment.yml
conda activate math-gesture
```

Pruebas y calidad:

```powershell
pytest
ruff check .
```

## Modos

El selector **Visualización** cambia entre:

- **Superficie matemática:** parser SymPy seguro y superficie OpenGL original.
- **Campo eléctrico:** cargas, vectores, líneas RK4 y fuerzas netas.
- **Potencial eléctrico:** plano de potencial con singularidades visualmente
  limitadas, sin alterar los valores físicos.
- **Campo magnético:** conductor recto, espira, dipolo y campo aproximado de una
  carga móvil.

El mouse mantiene la rotación y zoom estándar de `GLViewWidget`. Los gestos de
cámara se conservan cuando ninguna mano tiene un objeto. La opción **Bloquear
cámara al manipular** está activada inicialmente.

## Escena eléctrica

Hay presets de carga positiva, negativa, dipolo, pares del mismo signo,
cuadrupolo, tres cargas y escena vacía. Las cargas se editan en culombios y
kilogramos; la GUI ofrece µC para facilitar la entrada.

Visualizaciones independientes:

- vectores sobre XY, XZ, YZ o malla 3D;
- líneas de campo;
- potencial;
- magnitud por color;
- fuerzas;
- etiquetas y trayectorias.

La electrostática usa softening configurable:

```text
E(r) = k Σ qᵢ(r-rᵢ) / (|r-rᵢ|² + ε²)^(3/2)
V(r) = k Σ qᵢ / sqrt(|r-rᵢ|² + ε²)
```

El softening evita infinitos numéricos cerca de las fuentes. La longitud de las
flechas se comprime con `log1p`; no reemplaza la magnitud física almacenada.

## Dos manos

MediaPipe se configura para un máximo de dos manos. Cada mano mantiene una
identidad `LEFT` o `RIGHT` con continuidad de muñeca entre frames.

La cámara se refleja horizontalmente antes del tracking y de la visualización.
Esto mantiene la convención de cámara frontal: la mano derecha aparece como
`RIGHT` y el cursor se desplaza en la misma dirección visible que la mano.

1. Coloca el cursor formado por las tres puntas sobre una carga.
2. Junta pulgar, índice y dedo medio durante varios frames.
3. Mueve la mano; la carga se desplaza sobre un plano paralelo a la cámara.
4. Acerca o aleja la mano para aplicar profundidad relativa.
5. Separa cualquiera de los tres dedos durante varios frames para soltarla.

El offset inicial evita saltos. Cada mano posee como máximo una carga, un objeto
solo puede tener un propietario y perder una mano no libera el objeto de la
otra. La profundidad usa un clutch basado en el cambio relativo del tamaño de
la palma; al soltar queda fija. Puede desactivarse desde el panel.

Los cursores azules/rosas representan LEFT/RIGHT. Una línea y la etiqueta
«Agarrando» muestran el objeto controlado.

La pinza de dos dedos —pulgar e índice— queda reservada para el zoom de cámara.
Para restablecer la vista, mantén el puño completamente cerrado durante un
segundo. El reinicio se dispara una sola vez por cada cierre sostenido.

## Dinámica

- `MANUAL`: las cargas permanecen donde se sueltan.
- `PAUSED`: posiciones y velocidades quedan congeladas.
- `PHYSICS`: integración semi-implícita a timestep fijo con acumulador,
  amortiguamiento, límite de substeps, velocidad y aceleración.

Las cargas fijas o agarradas son cinemáticas. El impulso al soltar está
desactivado inicialmente. Softening, distancia mínima y separación correctiva
suave evitan NaN y rebotes explosivos.

## Magnetismo

Se implementan:

- conductor infinito arbitrario, con regla de la mano derecha;
- espira mediante Biot–Savart vectorizado por puntos y segmentos;
- dipolo magnético con softening;
- aproximación no relativista `B≈μ₀q(v×r)/(4πr³)` para cargas móviles.

La aproximación de carga móvil no debe usarse a velocidades relativistas. La
GUI la identifica explícitamente como experimental.

## Rendimiento

- cámara: objetivo aproximado de 30 FPS;
- render y dinámica: timer de 16 ms;
- campo vectorial: timer de 75 ms cuando está dirty;
- líneas: timer de 550 ms y worker dedicado;
- malla plana inicial: 20×20;
- malla 3D limitada inicialmente a un máximo de 12³;
- espira: 96 segmentos iniciales.

Las líneas regresan como arrays NumPy mediante una señal Qt. Un `generation_id`
descarta resultados obsoletos. Solo el hilo principal modifica OpenGL.

## Escenarios JSON

**Exportar estado** guarda fuentes, posiciones, velocidades, masas, parámetros
y configuración visual. **Importar estado** valida versión y tipos antes de
crear dataclasses; el JSON nunca se ejecuta como código.

## Cámara en Windows

- Cierra Teams, Zoom u otras aplicaciones que ocupen la cámara.
- Habilita aplicaciones de escritorio en **Privacidad y seguridad > Cámara**.
- Se intenta primero DirectShow y luego el backend predeterminado.
- MediaPipe Tasks usa `assets/hand_landmarker.task`, incluido en el proyecto.
- `opencv-python-headless` es suficiente: los frames se muestran con Qt.

## Diagnóstico

`DEBUG_INTERACTION` en `interaction/hand_object_controller.py` habilita el punto
central para diagnóstico de interacción. Las pruebas no requieren webcam ni un
contexto OpenGL real.

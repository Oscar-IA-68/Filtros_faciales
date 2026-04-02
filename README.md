# Filtros Faciales en Tiempo Real

Proyecto en Python con OpenCV + MediaPipe para detectar rostro y aplicar filtros 2D/3D en vivo:

- Bigote (con cambio de asset en tiempo real)
- Lentes
- Sombrero
- Malla 3D (GLB/OBJ) proyectada sobre la cabeza

## Caracteristicas

- Captura de video desde webcam local o camara IP.
- Deteccion facial con MediaPipe FaceMesh.
- Pipeline modular de filtros (`FilterPipeline`) para activar/desactivar efectos.
- Controles por teclado para modificar posicion y modo de render en vivo.
- Configuracion local via `.env` (sin hardcodear datos en el codigo).

## Requisitos

- Python 3.11 (recomendado)
- Camara local o URL de camara IP (opcional)

## Instalacion

1. Clona el repositorio.
2. Instala dependencias:

```powershell
py -3.11 -m pip install -r requirements.txt
```

## Configuracion (.env)

Este proyecto usa variables de entorno para configuracion local.

1. Crea tu archivo `.env` desde la plantilla:

```powershell
Copy-Item .env.example .env
```

2. Edita `.env` segun tu caso:

```env
IP_CAM_URL=
```

- Si `IP_CAM_URL` esta vacio, se usa webcam local (`id=0`).
- Si colocas una URL (por ejemplo `http://IP:PUERTO/video`), se usa camara IP.

## Ejecucion

```powershell
py -3.11 main.py
```

## Controles de Teclado

- `q`: salir
- `n`: siguiente bigote
- `a` / `d`: mover bigote izquierda / derecha
- `e`: activar/desactivar lentes
- `h`: activar/desactivar sombrero
- `j` / `k`: subir / bajar sombrero
- `r`: activar/desactivar filtro 3D
- `1` / `2` / `3`: modo 3D `points` / `wireframe` / `solid`
- `u` / `i`: acercar / alejar modelo 3D (eje Z)
- `m` / `,`: subir / bajar modelo 3D (eje Y)
- `+` / `-`: aumentar / disminuir escala del modelo 3D
- `s`: imprimir estado actual del filtro 3D

## Estructura del Proyecto

```text
.
|-- main.py
|-- camera_manager.py
|-- face_detector.py
|-- requirements.txt
|-- .env.example
|-- assets/
|   |-- lentes.png
|   |-- sombrero_flotante.png
|   |-- sphere_orange.glb
|   `-- mostachos/
|       |-- mostacho_oscuro.png
|       `-- mostacho_poblado.png
`-- filters/
	|-- base_filter.py
	|-- filter_Pipeline.py
	|-- mustache_filter.py
	|-- eye_filter.py
	|-- hat_filter.py
	`-- filtro3d.py
```

## Arquitectura Rapida

- `main.py`: inicializa camara, detector y pipeline; maneja controles.
- `camera_manager.py`: abre webcam o stream IP y entrega frames espejados.
- `face_detector.py`: encapsula MediaPipe FaceMesh.
- `filters/filter_Pipeline.py`: aplica filtros habilitados en orden.
- `filters/*.py`: implementaciones concretas de cada efecto visual.

## Seguridad

- `.env` esta ignorado por Git en `.gitignore`.
- No se almacenan claves/tokens en el repositorio.
- Evita subir URLs privadas o credenciales en commits.

## Troubleshooting

- Si falta `mediapipe`, reinstala dependencias con `requirements.txt`.
- Si la camara no abre, verifica permisos del sistema y cierre de otras apps que la usen.
- Si usas camara IP, valida que la URL responda en el navegador.
- Si el filtro 3D falla, verifica el archivo del modelo y que las dependencias esten instaladas.

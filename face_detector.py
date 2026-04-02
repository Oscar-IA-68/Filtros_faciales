import cv2
from typing import Optional

try:
	import mediapipe as mp
except ImportError:  # Mensaje claro si falta mediapipe
	mp = None


class FaceDetector:
	"""Detector de rostros basado en MediaPipe FaceMesh.

	Atributos del constructor:
	- static_image_mode (bool): Modo imagen estática o video.
	- max_num_faces (int): Número máximo de caras a detectar.
	- refine_landmarks (bool): Landmarks precisos (ojos/labios) si True.
	- min_detection_confidence (float): Confianza mínima para detectar.
	- min_tracking_confidence (float): Confianza mínima para seguir.
	"""

	def __init__(
		self,
		static_image_mode: bool,
		max_num_faces: int,
		refine_landmarks: bool,
		min_detection_confidence: float,
		min_tracking_confidence: float,
	) -> None:
		if mp is None:
			raise ImportError(
				"mediapipe no está instalado. Instálalo con: py -3.11 -m pip install mediapipe"
			)

		# Guardar parámetros
		self.static_image_mode = static_image_mode
		self.max_num_faces = max_num_faces
		self.refine_landmarks = refine_landmarks
		self.min_detection_confidence = min_detection_confidence
		self.min_tracking_confidence = min_tracking_confidence

		# Guardar el módulo de FaceMesh de MediaPipe
		self.mp_face_mesh = mp.solutions.face_mesh

		# Crear el objeto detector FaceMesh
		self.face_mesh = self.mp_face_mesh.FaceMesh(
			static_image_mode=self.static_image_mode,
			max_num_faces=self.max_num_faces,
			refine_landmarks=self.refine_landmarks,
			min_detection_confidence=self.min_detection_confidence,
			min_tracking_confidence=self.min_tracking_confidence,
		)

		# Guardar el módulo para dibujar
		self.mp_drawing = mp.solutions.drawing_utils
		self.mp_drawing_styles = mp.solutions.drawing_styles

	def detect(self, img):
		"""Convierte BGR a RGB y obtiene los landmarks faciales.

		Retorna una lista de `NormalizedLandmarkList` (una por rostro) o una lista vacía si no hay detecciones.
		"""
		if img is None:
			return []
		rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
		results = self.face_mesh.process(rgb)
		return results.multi_face_landmarks or []

	def draw(self, img, faces_landmarks):
		"""Dibuja la malla facial sobre el frame (teselación + contornos [+ iris si hay]).

		Modifica la imagen en sitio y la retorna.
		"""
		if not faces_landmarks:
			return img

		# Estilos por defecto de MediaPipe
		tess_style = self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
		cont_style = self.mp_drawing_styles.get_default_face_mesh_contours_style()

		for face_landmarks in faces_landmarks:
			# Teselación (activada)
			self.mp_drawing.draw_landmarks(
				image=img,
				landmark_list=face_landmarks,
				connections=self.mp_face_mesh.FACEMESH_TESSELATION,
				landmark_drawing_spec=None,
				connection_drawing_spec=tess_style,
			)

			# Contornos
			self.mp_drawing.draw_landmarks(
				image=img,
				landmark_list=face_landmarks,
				connections=self.mp_face_mesh.FACEMESH_CONTOURS,
				landmark_drawing_spec=None,
				connection_drawing_spec=cont_style,
			)

			# Iris (si refine_landmarks está activado y conexiones existen)
			if getattr(self, "refine_landmarks", False):
				try:
					iris_style = self.mp_drawing_styles.get_default_face_mesh_iris_connections_style()
					self.mp_drawing.draw_landmarks(
						image=img,
						landmark_list=face_landmarks,
						connections=self.mp_face_mesh.FACEMESH_IRISES,
						landmark_drawing_spec=None,
						connection_drawing_spec=iris_style,
					)
				except Exception:
					# Si la versión no soporta estilos/iris, omitir silenciosamente
					pass

		return img

	def landmark_xy(self, img, landmark):
		"""Convierte un landmark normalizado (0–1) a coordenadas de píxeles (x, y).

		Ajusta los valores para que queden dentro de los límites de la imagen.
		"""
		h, w = img.shape[:2]
		x = int(round(landmark.x * w))
		y = int(round(landmark.y * h))
		# Clamp a los límites del frame
		x = 0 if x < 0 else (w - 1 if x >= w else x)
		y = 0 if y < 0 else (h - 1 if y >= h else y)
		return x, y


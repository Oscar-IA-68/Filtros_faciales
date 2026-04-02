from abc import ABC, abstractmethod
from typing import Any, List


class BaseFilter(ABC):
	"""Clase base abstracta para filtros faciales.

	Parámetros comunes:
	- frame: imagen BGR de OpenCV sobre la que se aplica el filtro
	- landmarks: lista de landmarks (por ejemplo, MediaPipe multi_face_landmarks)
	"""

	def __init__(self, frame, landmarks: List[Any]):
		self.frame = frame
		self.landmarks = landmarks

	@abstractmethod
	def Aply(self):
		"""Aplica el filtro sobre self.frame usando self.landmarks y retorna el frame modificado."""
		raise NotImplementedError



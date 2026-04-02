from typing import Any, List
import os

import cv2
import numpy as np

from filters.base_filter import BaseFilter

class EyeFilter(BaseFilter):
	"""Filtro de ojos (lentes/antifaz) basado en una imagen PNG RGBA.

	Parámetros principales:
	- png_path: ruta al PNG RGBA del accesorio. Por defecto usa assets/lentes.png
	- scale_factor: ancho del accesorio relativo a la distancia entre ojos (span)
	- y_offset_ratio: desplazamiento vertical relativo al span (positivo hacia abajo)
	"""

	def __init__(
		self,
		frame,
		landmarks: List[Any],
		png_path: str | None = None,
		scale_factor: float = 2.0,
		y_offset_ratio: float = 0.0,
	) -> None:
		super().__init__(frame, landmarks)

		# Resolver ruta por defecto: assets/lentes.png
		if not png_path:
			base_dir = os.path.dirname(os.path.dirname(__file__))  # Proyecto raíz
			png_path = os.path.join(base_dir, 'assets', 'lentes.png')

		overlay = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
		if overlay is None:
			raise ValueError(f"No se pudo cargar la imagen del filtro en: {png_path}")
		if overlay.ndim != 3 or overlay.shape[2] != 4:
			raise ValueError("La imagen del filtro debe ser RGBA (4 canales) con transparencia")

		self.overlay_rgba: np.ndarray = overlay
		self.scale_factor: float = float(scale_factor)
		self.y_offset_ratio: float = float(y_offset_ratio)
		# Offset horizontal manual en píxeles
		self.x_offset_px: int = 0

	def add_offset_x(self, dx: int):
		"""Ajusta el desplazamiento horizontal en píxeles (izq/der)."""
		self.x_offset_px += int(dx)

	def _lm_xy(self, frame: np.ndarray, lm) -> tuple[int, int]:
		"""Convierte un landmark normalizado (0–1) a coordenadas de píxeles enteros."""
		h, w = frame.shape[:2]
		x = int(round(lm.x * w))
		y = int(round(lm.y * h))
		x = 0 if x < 0 else (w - 1 if x >= w else x)
		y = 0 if y < 0 else (h - 1 if y >= h else y)
		return x, y

	def _eye_span_and_center(self, frame: np.ndarray, face_landmarks) -> tuple[float, tuple[int, int]] | None:
		"""Calcula la distancia (span) entre ojos y el centro geométrico.

		Usa los índices de MediaPipe FaceMesh 33 (ojo izquierdo desde la vista de la cámara) y 263 (ojo derecho).
		Retorna (span_en_pixeles, (cx, cy)) o None si no hay landmarks suficientes.
		"""
		if face_landmarks is None:
			return None
		lms = getattr(face_landmarks, "landmark", None)
		if not lms or len(lms) <= 263:
			return None

		idx_left, idx_right = 33, 263
		x1, y1 = self._lm_xy(frame, lms[idx_left])
		x2, y2 = self._lm_xy(frame, lms[idx_right])

		dx = x2 - x1
		dy = y2 - y1
		span = float((dx * dx + dy * dy) ** 0.5)
		cx = (x1 + x2) // 2
		cy = (y1 + y2) // 2
		return span, (cx, cy)

	def _overlay_rgba_on_bgr(self, frame: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
		"""Pone una imagen RGBA sobre un frame BGR en (x, y) con alpha blending (in-place)."""
		h, w = frame.shape[:2]
		oh, ow = rgba.shape[:2]

		x1, y1 = x, y
		x2, y2 = x + ow, y + oh

		if x1 >= w or y1 >= h or x2 <= 0 or y2 <= 0:
			return

		sx1 = max(0, x1)
		sy1 = max(0, y1)
		sx2 = min(w, x2)
		sy2 = min(h, y2)

		crop_x1 = sx1 - x1
		crop_y1 = sy1 - y1
		crop_x2 = crop_x1 + (sx2 - sx1)
		crop_y2 = crop_y1 + (sy2 - sy1)

		roi = frame[sy1:sy2, sx1:sx2]
		crop = rgba[crop_y1:crop_y2, crop_x1:crop_x2]

		rgb = crop[..., :3]
		alpha = crop[..., 3:4].astype(np.float32) / 255.0
		roi_f = roi.astype(np.float32)
		rgb_f = rgb.astype(np.float32)
		blended = alpha * rgb_f + (1.0 - alpha) * roi_f
		roi[:] = blended.astype(np.uint8)

	def Aply(self):
		"""Escala y posiciona los lentes centrados entre los ojos, con offsets, y superpone."""
		img = self.frame
		if img is None or not self.landmarks:
			return img

		face = self.landmarks[0]
		res = self._eye_span_and_center(img, face)
		if res is None:
			return img
		span, (cx, cy) = res

		# Calcular ancho objetivo según span entre ojos
		target_w = max(1, int(round(span * self.scale_factor)))
		oh, ow = self.overlay_rgba.shape[:2]
		scale = target_w / float(ow)
		new_w = max(1, int(round(ow * scale)))
		new_h = max(1, int(round(oh * scale)))
		overlay_resized = cv2.resize(self.overlay_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)

		# Desplazamiento vertical relativo al span (positivo hacia abajo)
		y_offset_px = int(round(self.y_offset_ratio * span))

		x = cx + self.x_offset_px - new_w // 2
		y = cy + y_offset_px - new_h // 2

		self._overlay_rgba_on_bgr(img, overlay_resized, x, y)
		return img


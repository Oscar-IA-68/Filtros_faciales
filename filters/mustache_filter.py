from typing import Any, List, Optional, Tuple
import os
import glob

import cv2
import numpy as np

from filters.base_filter import BaseFilter


class MustacheFilter(BaseFilter):
	"""Filtro de bigote basado en una imagen PNG con canal alfa (RGBA).

	Esta clase hereda de BaseFilter y agrega:
	- Carga de PNG con cv2.imread(..., cv2.IMREAD_UNCHANGED)
	- Verificación de 4 canales (RGBA)
	- Parámetros de tamaño objetivo y desplazamiento vertical
	"""

	def __init__(
		self,
		frame,
		landmarks: List[Any],
		png_path: str,
		target_width_px: int,
		y_offset_px: int = 0,
		asset_paths: Optional[List[str]] = None,
	) -> None:
		# Inicializar atributos base
		super().__init__(frame, landmarks)

		# Cargar la imagen PNG del mostacho (acepta BGR o RGBA)
		overlay = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
		if overlay is None:
			raise ValueError(f"No se pudo cargar la imagen PNG en la ruta: {png_path}")
		if overlay.ndim == 3 and overlay.shape[2] == 4:
			self.overlay_rgba = overlay
		elif overlay.ndim == 3 and overlay.shape[2] == 3:
			# Convertir BGR → BGRA con alfa opaco (255)
			alpha = np.full((overlay.shape[0], overlay.shape[1], 1), 255, dtype=np.uint8)
			self.overlay_rgba = np.concatenate([overlay, alpha], axis=2)
		elif overlay.ndim == 2:
			# Imagen en escala de grises → expandir a BGRA
			bgr = cv2.cvtColor(overlay, cv2.COLOR_GRAY2BGR)
			alpha = np.full((overlay.shape[0], overlay.shape[1], 1), 255, dtype=np.uint8)
			self.overlay_rgba = np.concatenate([bgr, alpha], axis=2)
		else:
			raise ValueError("Formato de imagen no soportado para el bigote (se espera 3 o 4 canales)")
		self.target_width_px: int = int(target_width_px)
		self.y_offset_px: int = int(y_offset_px)

		# Gestión de múltiples assets (PNGs de mostacho)
		if asset_paths:
			self.assets, self.asset_paths = self._load_assets_from_list(asset_paths)
		else:
			self.assets, self.asset_paths = self._load_assets_from_folder()
		if not self.assets:
			# Fallback al PNG cargado explícitamente
			self.assets = [self.overlay_rgba]
			self.asset_paths = [png_path]
		# Establecer overlay activo desde la lista
		self.overlay_rgba = self.assets[0]
		self.asset_index: int = 0
		# Offset horizontal adicional (izquierda/ derecha)
		self.x_offset_px: int = 0

		# Debug: listar assets encontrados
		try:
			print(f"[mustache] encontrados {len(self.assets)} assets:")
			for i, p in enumerate(self.asset_paths):
				print(f"  {i+1:02d}. {os.path.basename(p)}")
		except Exception:
			pass

	def _load_assets_from_folder(self) -> Tuple[List[np.ndarray], List[str]]:
		"""Carga todos los PNGs RGBA en assets/mostachos.

		Busca la carpeta a partir del directorio del proyecto (dos niveles arriba de este archivo).
		"""
		# Base del proyecto: .../Filtros_Faciales
		base_dir = os.path.dirname(os.path.dirname(__file__))
		mostachos_dir1 = os.path.join(base_dir, 'assets', 'mostachos')
		# Fallback: ruta relativa al directorio actual de trabajo
		mostachos_dir2 = os.path.join(os.getcwd(), 'assets', 'mostachos')

		paths: List[str] = []
		for folder in [mostachos_dir1, mostachos_dir2]:
			patterns = [os.path.join(folder, '*.png'), os.path.join(folder, '*.PNG')]
			for pat in patterns:
				paths.extend(glob.glob(pat))

		unique_paths = sorted(list(dict.fromkeys(paths)))  # dedup + sort
		assets: List[np.ndarray] = []
		loaded_paths: List[str] = []
		for p in unique_paths:
			img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
			if img is None:
				continue
			# Acepta RGBA directamente; si es BGR agrega alfa opaco; si es GRAY expande
			if img.ndim == 3 and img.shape[2] == 4:
				assets.append(img)
				loaded_paths.append(p)
			elif img.ndim == 3 and img.shape[2] == 3:
				alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
				assets.append(np.concatenate([img, alpha], axis=2))
				loaded_paths.append(p)
			elif img.ndim == 2:
				bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
				alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
				assets.append(np.concatenate([bgr, alpha], axis=2))
				loaded_paths.append(p)
		return assets, loaded_paths

	def _load_assets_from_list(self, files: List[str]) -> Tuple[List[np.ndarray], List[str]]:
		assets: List[np.ndarray] = []
		loaded_paths: List[str] = []
		for p in files:
			img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
			if img is None:
				continue
			if img.ndim == 3 and img.shape[2] == 4:
				assets.append(img)
				loaded_paths.append(p)
			elif img.ndim == 3 and img.shape[2] == 3:
				alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
				assets.append(np.concatenate([img, alpha], axis=2))
				loaded_paths.append(p)
			elif img.ndim == 2:
				bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
				alpha = np.full((img.shape[0], img.shape[1], 1), 255, dtype=np.uint8)
				assets.append(np.concatenate([bgr, alpha], axis=2))
				loaded_paths.append(p)
		return assets, loaded_paths

	def next_asset(self):
		"""Avanza al siguiente PNG de mostacho en la lista de assets."""
		if not self.assets:
			return 0
		self.asset_index = (self.asset_index + 1) % len(self.assets)
		self.overlay_rgba = self.assets[self.asset_index]
		return self.asset_index

	def add_offset_x(self, dx: int):
		"""Ajusta el desplazamiento horizontal del mostacho en píxeles."""
		self.x_offset_px += int(dx)

	def _landmark_to_xy(self, img, landmark):
		"""Convierte coordenadas normalizadas (0–1) a píxeles enteros."""
		h, w = img.shape[:2]
		x = int(round(landmark.x * w))
		y = int(round(landmark.y * h))
		x = 0 if x < 0 else (w - 1 if x >= w else x)
		y = 0 if y < 0 else (h - 1 if y >= h else y)
		return x, y

	def _overlay_rgba_on_bgr(self, frame: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
		"""Pone una imagen RGBA sobre un frame BGR en (x, y) con alpha blending.

		Modifica el frame in-place.
		"""
		h, w = frame.shape[:2]
		oh, ow = rgba.shape[:2]

		# Límites de destino
		x1, y1 = x, y
		x2, y2 = x + ow, y + oh

		# Recortar si se sale del frame
		if x1 >= w or y1 >= h or x2 <= 0 or y2 <= 0:
			return  # completamente fuera

		# Ajustes para ROI en destino
		sx1 = max(0, x1)
		sy1 = max(0, y1)
		sx2 = min(w, x2)
		sy2 = min(h, y2)

		# Ajustes equivalentes para fuente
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
		"""Prepara, escala, posiciona y superpone el bigote sobre el rostro."""
		img = self.frame
		if img is None or not self.landmarks:
			return img

		# Seleccionar el primer rostro detectado (se puede extender a múltiples)
		face = self.landmarks[0]
		lms = getattr(face, "landmark", None)
		if not lms or len(lms) < 2:
			return img

		# Usamos el landmark de la nariz como referencia (índice común: 1 o 2 según el modelo)
		# Para FaceMesh, una buena referencia para debajo de la nariz suele ser el 2 (tip of nose)
		# Si tu dataset usa otros índices, ajústalo aquí.
		nose_idx = 2 if len(lms) > 2 else 1
		x_nose, y_nose = self._landmark_to_xy(img, lms[nose_idx])

		# Escalado del PNG al ancho objetivo
		oh, ow = self.overlay_rgba.shape[:2]
		scale = self.target_width_px / float(ow)
		new_w = max(1, int(round(ow * scale)))
		new_h = max(1, int(round(oh * scale)))
		overlay_resized = cv2.resize(self.overlay_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)

		# Posicionamiento: centrar bajo la nariz con offset vertical
		x = x_nose + self.x_offset_px - new_w // 2
		y = y_nose + self.y_offset_px - new_h // 2

		# Componer con alpha
		self._overlay_rgba_on_bgr(img, overlay_resized, x, y)
		return img


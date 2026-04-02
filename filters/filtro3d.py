from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional, Tuple
import os
import math

import cv2
import numpy as np

from filters.base_filter import BaseFilter


@dataclass
class DrawParams:
	color: Tuple[int, int, int] = (0, 255, 0)  # BGR
	thickness: int = 2
	alpha: float = 1.0  # Opacidad del overlay (0..1)


class Filtro3d(BaseFilter):
	"""Filtro 3D que proyecta y dibuja un modelo de malla simple sobre la imagen.

	Constructor parámetros clave:
	- model_path: ruta a un archivo OBJ o GLB/GLTF
	- draw_params: color, grosor y alpha del overlay
	- camera_matrix: matriz intrínseca (3x3). Si no se da, se infiere del frame.
	- dist_coeffs: coeficientes de distorsión. Por requerimiento, se ignoran (ceros).
	- rvec, tvec: rotación y traslación iniciales del modelo en el mundo de la cámara.
	- mp_idxs: índices robustos de MediaPipe (por defecto [33, 263, 1, 61, 291, 199])
	- canon_face_3d: coordenadas 3D canónicas (metros relativos) correspondientes a mp_idxs
	"""

	def __init__(
		self,
		frame: np.ndarray,
		landmarks: List[Any],
		model_path: str,
		draw_params: Optional[DrawParams] = None,
		camera_matrix: Optional[np.ndarray] = None,
		dist_coeffs: Optional[np.ndarray] = None,
		rvec: Optional[np.ndarray] = None,
		tvec: Optional[np.ndarray] = None,
		mp_idxs: Optional[List[int]] = None,
		canon_face_3d: Optional[np.ndarray] = None,
	) -> None:
		# Base
		super().__init__(frame, landmarks)

		# 1) Cargar y normalizar el modelo (preferir trimesh: load_mesh_norm)
		try:
			# Un tamaño un poco menor ayuda a evitar que el modelo salga del frustum
			v_norm, faces = self.load_mesh_norm(model_path, target_size=0.14)
		except Exception:
			# Fallback: loader interno + normalización por bbox a target_size
			verts, faces = self._load_model(model_path)
			if verts.size == 0:
				raise ValueError(f"No se pudieron cargar vértices del modelo: {model_path}")
			v_norm = self._normalize_to_bbox_size(verts, target_size=0.14)

		self.vertices_norm: np.ndarray = v_norm.astype(np.float32)  # (N, 3)
		# 2) Guardar caras y derivar aristas únicas
		self.faces: np.ndarray = np.asarray(faces, dtype=np.int32) if faces is not None else np.zeros((0, 3), np.int32)
		self.edges: List[Tuple[int, int]] = self._faces_to_unique_edges(self.faces)

		# 4) Parámetros de dibujo
		self.draw: DrawParams = draw_params if draw_params is not None else DrawParams()
		# Normalizar alpha a [0,1]
		self.draw.alpha = float(max(0.0, min(1.0, self.draw.alpha)))

		# Modo de render: 'auto' | 'points' | 'wireframe' | 'solid'
		self.render_mode: str = 'auto'

		# 5) Inicializar cámara
		if camera_matrix is not None and camera_matrix.shape == (3, 3):
			self.camera_matrix = camera_matrix.astype(np.float32)
		else:
			# Inferir intrínsecos básicos del frame (aprox.)
			self.camera_matrix = self.K_from_frame(self.frame)

		# 6) Coeficientes de distorsión: se consideran cero según requerimiento
		self.dist_coeffs = (
			np.zeros((5, 1), dtype=np.float32)
			if dist_coeffs is None
			else np.zeros((5, 1), dtype=np.float32)
		)

		# 7) Rotación/Traslación iniciales
		self.rvec = rvec.astype(np.float32) if rvec is not None else np.zeros((3, 1), np.float32)
		self.tvec = tvec.astype(np.float32) if tvec is not None else np.zeros((3, 1), np.float32)

		# 7b) Suavizado opcional de pose para evitar parpadeos
		self._pose_smooth: bool = True
		self._pose_alpha: float = 0.4  # 0..1, mayor = más responsivo, menor = más suave

		# 7c) Ajustes del modelo: escala y desplazamiento local (en marco de la cabeza)
		# Empuja el modelo ligeramente hacia arriba (Y+) y hacia delante (Z+), sobre la cabeza
		self.model_scale: float = 1.0
		self.model_offset: np.ndarray = np.array([0.0, 0.10, 0.08], dtype=np.float32)

		# 7d) Estado de validación de pose
		self._has_valid_pose: bool = False

		# 8) Puntos robustos de MediaPipe y modelo canónico 3D para solvePnP
		self.mp_idxs: List[int] = mp_idxs if mp_idxs is not None else [33, 263, 1, 61, 291, 199]
		if canon_face_3d is not None:
			self.canon_face_3d = canon_face_3d.astype(np.float32)
		else:
			# Coordenadas canónicas aproximadas (metros relativos) en el orden de mp_idxs
			# [left eye outer, right eye outer, nose tip, mouth left, mouth right, chin]
			self.canon_face_3d = np.array(
				[
					[-0.035,  0.035, -0.020],  # ojo izq externo (33)
					[ 0.035,  0.035, -0.020],  # ojo der externo (263)
					[ 0.000,  0.000,  0.060],  # punta nariz (1)
					[-0.025, -0.020, -0.020],  # comisura izq (61)
					[ 0.025, -0.020, -0.020],  # comisura der (291)
					[ 0.000, -0.055, -0.020],  # mentón (199)
				],
				dtype=np.float32,
			)

	def load_mesh_norm(self, path: str, target_size: float = 0.18) -> Tuple[np.ndarray, np.ndarray]:
		"""Carga un .glb/.gltf/.obj con trimesh, centra y escala el bounding box a target_size.

		Pasos:
		- trimesh.load(path)
		- V = mesh.vertices; F = mesh.faces
		- Centrado: V -= V.mean(axis=0)
		- Escalado: hacer que el tamaño del bbox (lado máximo) sea target_size (metros)
		Devuelve (V, F) como float32 e int32.
		"""
		try:
			import trimesh  # type: ignore
		except Exception as e:
			raise ImportError("Se requiere trimesh para load_mesh_norm. Instálalo con 'pip install trimesh'.") from e

		mesh = trimesh.load(path, force='mesh')
		if mesh.is_empty:
			raise ValueError(f"El archivo de malla está vacío o no es válido: {path}")

		V = np.asarray(mesh.vertices, dtype=np.float32)
		F = np.asarray(mesh.faces, dtype=np.int32)
		if V.size == 0 or F.size == 0:
			raise ValueError(f"No se encontraron vértices/caras en: {path}")

		# Centrar en el origen
		V = V - V.mean(axis=0, keepdims=True)

		# Escalar por tamaño del bounding box (lado máximo)
		bbox_min = V.min(axis=0)
		bbox_max = V.max(axis=0)
		bbox_size = bbox_max - bbox_min
		max_side = float(np.max(bbox_size))
		if max_side > 0:
			scale = target_size / max_side
			V = V * scale

		return V.astype(np.float32), F.astype(np.int32)

	# --- helpers de carga ---
	def _load_model(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
		"""Carga un modelo OBJ nativo o GLB via trimesh si está disponible.

		Retorna (vertices (N,3), faces (M,3 int)). Si el modelo no tiene caras trianguladas,
		se intenta triangulación simple cuando sea posible.
		"""
		ext = os.path.splitext(path)[1].lower()
		if ext == ".obj":
			return self._load_obj(path)
		# GLB/GLTF vía trimesh si existe
		if ext in (".glb", ".gltf"):
			try:
				import trimesh  # type: ignore

				mesh = trimesh.load(path, force='mesh')
				verts = np.asarray(mesh.vertices, dtype=np.float32)
				faces = np.asarray(mesh.faces, dtype=np.int32)
				return verts, faces
			except Exception as e:
				raise ValueError(f"No se pudo cargar GLB/GLTF sin trimesh instalado: {e}")
		raise ValueError(f"Formato de modelo no soportado: {ext}")

	def _load_obj(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
		verts: List[List[float]] = []
		faces: List[List[int]] = []
		with open(path, 'r', encoding='utf-8', errors='ignore') as f:
			for line in f:
				if line.startswith('v '):
					parts = line.strip().split()
					if len(parts) >= 4:
						verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
				elif line.startswith('f '):
					parts = line.strip().split()[1:]
					# Soportar f con formatos como "i", "i/j/k"
					idxs: List[int] = []
					for p in parts:
						idx = p.split('/')[0]
						try:
							idxs.append(int(idx) - 1)
						except:
							pass
					# Triangulación fan si polígono > 3
					for i in range(1, len(idxs) - 1):
						faces.append([idxs[0], idxs[i], idxs[i + 1]])
		v = np.array(verts, dtype=np.float32) if verts else np.zeros((0, 3), np.float32)
		f = np.array(faces, dtype=np.int32) if faces else np.zeros((0, 3), np.int32)
		return v, f

	# --- normalización y topología ---
	def _normalize_to_bbox_size(self, verts: np.ndarray, target_size: float) -> np.ndarray:
		if verts.size == 0:
			return verts
		v = verts - verts.mean(axis=0, keepdims=True)
		bbox_min = v.min(axis=0)
		bbox_max = v.max(axis=0)
		max_side = float(np.max(bbox_max - bbox_min))
		if max_side > 0:
			v = v * (target_size / max_side)
		return v

	def _faces_to_unique_edges(self, faces: np.ndarray) -> List[Tuple[int, int]]:
		edges = set()
		for tri in faces:
			if len(tri) != 3:
				continue
			i, j, k = int(tri[0]), int(tri[1]), int(tri[2])
			for a, b in ((i, j), (j, k), (k, i)):
				if a == b:
					continue
				e = (a, b) if a < b else (b, a)
				edges.add(e)
		return sorted(list(edges))

	def K_from_frame(self, frame: np.ndarray) -> np.ndarray:
		"""Calcula la matriz intrínseca K a partir del tamaño del frame.

		Usa una focal aproximada f = 0.9 * (w + h)/2 y centro óptico en el centro de la imagen.
		Focal grande (telefoto) reduce perspectiva; focal pequeña (gran angular) incrementa perspectiva.
		"""
		h, w = frame.shape[:2]
		# Focal ligeramente mayor para aumentar tamaño aparente y estabilidad
		f = 1.1 * (w + h) / 2.0
		cx, cy = w / 2.0, h / 2.0
		K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float32)
		return K

	def mp_to_px(self, img_w: int, img_h: int, lm, idx: int) -> Tuple[int, int]:
		"""Convierte un landmark normalizado de MediaPipe a píxeles (u, v).

		lm: estructura con atributo 'landmark' indexable (multi_face_landmarks[0]).
		idx: índice del punto deseado.
		"""
		pts = getattr(lm, 'landmark', None)
		if not pts or idx < 0 or idx >= len(pts):
			return 0, 0
		x = int(round(pts[idx].x * img_w))
		y = int(round(pts[idx].y * img_h))
		# Clampeo a bordes válidos
		u = 0 if x < 0 else (img_w - 1 if x >= img_w else x)
		v = 0 if y < 0 else (img_h - 1 if y >= img_h else y)
		return u, v

	def face_points_2d(self, frame: np.ndarray, lm) -> np.ndarray:
		"""Devuelve los 6 puntos 2D (px) para self.mp_idxs usando mp_to_px.

		Estos 6 puntos en píxeles (u,v) se corresponden con self.canon_face_3d y
		se usan para solvePnP (estimación de pose de cabeza).
		"""
		h, w = frame.shape[:2]
		pts_2d: List[Tuple[int, int]] = []
		for idx in self.mp_idxs:
			u, v = self.mp_to_px(w, h, lm, idx)
			pts_2d.append((u, v))
		return np.asarray(pts_2d, dtype=np.float32)

	def Connect_head(self, frame: np.ndarray, lm) -> bool:
		"""Estima la pose de la cabeza (rvec, tvec) y la conecta al rostro real.

		Usa las correspondencias 3D↔2D entre self.canon_face_3d (6x3) y los puntos
		2D de la cara en píxeles (6x2) obtenidos con face_points_2d.
		Actualiza self.rvec y self.tvec si solvePnP tiene éxito.
		"""
		# Puntos 2D en pixeles
		img_pts = self.face_points_2d(frame, lm)
		if img_pts.shape != (len(self.mp_idxs), 2):
			return False

		obj_pts = self.canon_face_3d.reshape(-1, 3)
		if obj_pts.shape[0] != img_pts.shape[0]:
			return False

		# solvePnP
		# Usar la pose previa como conjetura inicial para estabilizar
		r_guess = self.rvec.copy() if isinstance(self.rvec, np.ndarray) else None
		t_guess = self.tvec.copy() if isinstance(self.tvec, np.ndarray) else None
		try:
			ok_pnp, rvec, tvec = cv2.solvePnP(
				objectPoints=obj_pts,
				imagePoints=img_pts,
				cameraMatrix=self.camera_matrix,
				distCoeffs=self.dist_coeffs,
				rvec=r_guess,
				tvec=t_guess,
				useExtrinsicGuess=True,
				flags=cv2.SOLVEPNP_ITERATIVE,
			)
		except Exception:
			ok_pnp, rvec, tvec = cv2.solvePnP(
				objectPoints=obj_pts,
				imagePoints=img_pts,
				cameraMatrix=self.camera_matrix,
				distCoeffs=self.dist_coeffs,
				flags=cv2.SOLVEPNP_ITERATIVE,
			)
		if ok_pnp:
			# Forzar una profundidad razonable usando la distancia entre ojos en píxeles
			try:
				w = frame.shape[1]
				h = frame.shape[0]
				uL, vL = self.mp_to_px(w, h, lm, self.mp_idxs[0])
				uR, vR = self.mp_to_px(w, h, lm, self.mp_idxs[1])
				d_px = math.hypot(float(uR - uL), float(vR - vL))
				if d_px > 1.0:
					# Distancia canónica entre ojos en nuestro modelo (~0.07 m)
					eye_3d = float(np.linalg.norm(self.canon_face_3d[1] - self.canon_face_3d[0]))
					f = float(self.camera_matrix[0, 0])
					z_target = f * eye_3d / d_px
					# Mezcla la profundidad hacia el objetivo y clampa
					z_new = float(tvec[2, 0])
					z_new = 0.7 * z_new + 0.3 * z_target
					z_new = max(0.15, min(2.5, z_new))
					tvec[2, 0] = z_new
			except Exception:
				pass

			# Suavizado exponencial (opcional)
			if self._pose_smooth:
				alpha = float(self._pose_alpha)
				if self.rvec is None or self.rvec.shape != rvec.shape:
					self.rvec = rvec.astype(np.float32)
				else:
					self.rvec = ((1.0 - alpha) * self.rvec + alpha * rvec).astype(np.float32)
				if self.tvec is None or self.tvec.shape != tvec.shape:
					self.tvec = tvec.astype(np.float32)
				else:
					self.tvec = ((1.0 - alpha) * self.tvec + alpha * tvec).astype(np.float32)
			else:
				self.rvec = rvec.astype(np.float32)
				self.tvec = tvec.astype(np.float32)
			# Validación simple: profundidad plausible
			if float(self.tvec[2, 0]) < 0.05 or float(self.tvec[2, 0]) > 3.0:
				# Rechazar y mantener la última pose válida si existe
				if self._has_valid_pose:
					return True
				return False
			self._has_valid_pose = True
			return True
		return False

	def project_with_depth(
		self,
		verts: np.ndarray,
		rvec: np.ndarray,
		tvec: np.ndarray,
		K: np.ndarray,
	) -> Tuple[np.ndarray, np.ndarray]:
		"""Proyecta vértices 3D y devuelve (pts2d, z_cam).

		- Usa cv2.projectPoints para obtener coordenadas en píxeles (u,v)
		- Convierte rvec a R (Rodrigues) y calcula X_cam = R*X + t → z_cam = profundidad
		"""
		# Proyección 2D
		obj = verts.reshape(-1, 1, 3).astype(np.float32)
		img_pts, _ = cv2.projectPoints(obj, rvec, tvec, K.astype(np.float32), self.dist_coeffs)
		pts2d = img_pts.reshape(-1, 2).astype(np.float32)

		# Profundidad en el sistema de la cámara
		R, _ = cv2.Rodrigues(rvec)
		X_cam = (R @ verts.T).T + tvec.reshape(1, 3)
		z_cam = X_cam[:, 2].astype(np.float32)
		return pts2d, z_cam

	def draw_wireframe(
		self,
		frame: np.ndarray,
		pts2d: np.ndarray,
		edges: Optional[List[Tuple[int, int]]] = None,
		color: Optional[Tuple[int, int, int]] = None,
		thickness: Optional[int] = None,
		alpha: Optional[float] = None,
		z_cam: Optional[np.ndarray] = None,
	) -> np.ndarray:
		"""Dibuja aristas (wireframe) con alpha blending.

		Si z_cam se provee, puede omitir líneas con vértices detrás de la cámara (z<=0).
		"""
		if pts2d is None or pts2d.size == 0:
			return frame
		C = color if color is not None else self.draw.color
		T = int(thickness if thickness is not None else self.draw.thickness)
		A = float(alpha if alpha is not None else self.draw.alpha)
		A = max(0.0, min(1.0, A))

		overlay = frame.copy()
		h, w = frame.shape[:2]
		E = edges if edges is not None else self.edges
		any_drawn = False
		for (i, j) in E:
			if z_cam is not None:
				# omitir si alguno va detrás de la cámara
				if i >= len(z_cam) or j >= len(z_cam) or z_cam[i] <= 0 or z_cam[j] <= 0:
					continue
			u1, v1 = int(round(pts2d[i, 0])), int(round(pts2d[i, 1]))
			u2, v2 = int(round(pts2d[j, 0])), int(round(pts2d[j, 1]))
			# OpenCV recorta líneas fuera del viewport
			cv2.line(overlay, (u1, v1), (u2, v2), C, T, lineType=cv2.LINE_AA)
			any_drawn = True

		# Si no se dibujó nada por el filtrado de z, intentar sin z filtering
		if not any_drawn:
			for (i, j) in E:
				u1, v1 = int(round(pts2d[i, 0])), int(round(pts2d[i, 1]))
				u2, v2 = int(round(pts2d[j, 0])), int(round(pts2d[j, 1]))
				cv2.line(overlay, (u1, v1), (u2, v2), C, T, lineType=cv2.LINE_AA)

		cv2.addWeighted(overlay, A, frame, 1.0 - A, 0.0, dst=frame)
		return frame

	def draw_solid(
		self,
		frame: np.ndarray,
		pts2d: np.ndarray,
		faces: np.ndarray,
		z_cam: np.ndarray,
		color: Optional[Tuple[int, int, int]] = None,
		alpha: Optional[float] = None,
	) -> np.ndarray:
		"""Dibuja el sólido rellenando triángulos ordenados por profundidad.

		- Si no hay caras, dibuja puntos.
		- Usa algoritmo del pintor: del fondo al frente (z grande primero).
		- Rellena con cv2.fillConvexPoly sobre un overlay y luego hace alpha blend.
		"""
		if pts2d is None or pts2d.size == 0:
			return frame

		C = color if color is not None else self.draw.color
		A = float(alpha if alpha is not None else self.draw.alpha)
		A = max(0.0, min(1.0, A))

		h, w = frame.shape[:2]
		overlay = frame.copy()

		# Sin caras: dibujar puntos
		if faces is None or faces.size == 0:
			for p in pts2d:
				u, v = int(round(p[0])), int(round(p[1]))
				if 0 <= u < w and 0 <= v < h:
					cv2.circle(overlay, (u, v), 2, C, -1, lineType=cv2.LINE_AA)
			# Blend
			cv2.addWeighted(overlay, A, frame, 1.0 - A, 0.0, dst=frame)
			return frame

		# Con caras: filtrar triángulos con vértices detrás de la cámara y
		# ordenar por profundidad media (fondo→frente)
		faces = faces.reshape(-1, 3)
		z = z_cam.reshape(-1)
		order = []
		for tri in faces:
			i, j, k = int(tri[0]), int(tri[1]), int(tri[2])
			# Omitir si alguno está detrás de la cámara
			if i >= len(z) or j >= len(z) or k >= len(z):
				continue
			if z[i] <= 0 or z[j] <= 0 or z[k] <= 0:
				continue
			zm = float((z[i] + z[j] + z[k]) / 3.0)
			order.append((zm, (i, j, k)))
		# fondo al frente: mayor z primero
		order.sort(key=lambda x: x[0], reverse=True)

		# Si todos los triángulos fueron descartados, hacer fallback a wireframe
		if not order:
			return self.draw_wireframe(frame, pts2d, edges=self.edges, color=C, alpha=A, z_cam=z)

		# Rellenar triángulos en overlay
		for _, (i, j, k) in order:
			poly = np.array([
				[pts2d[i, 0], pts2d[i, 1]],
				[pts2d[j, 0], pts2d[j, 1]],
				[pts2d[k, 0], pts2d[k, 1]],
			], dtype=np.int32)
			cv2.fillConvexPoly(overlay, poly, C, lineType=cv2.LINE_AA)

		# Alpha blend del overlay sobre el frame original
		cv2.addWeighted(overlay, A, frame, 1.0 - A, 0.0, dst=frame)
		return frame

	def set_render_mode(self, mode: str) -> None:
		"""Define el modo de render: 'auto' | 'points' | 'wireframe' | 'solid'."""
		mode = (mode or '').lower().strip()
		if mode in ('auto', 'points', 'wireframe', 'solid'):
			self.render_mode = mode
		else:
			self.render_mode = 'auto'

	def set_model_scale(self, scale: float) -> None:
		try:
			self.model_scale = float(scale)
		except Exception:
			pass

	def add_model_offset(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
		self.model_offset = (self.model_offset + np.array([dx, dy, dz], dtype=np.float32)).astype(np.float32)

	def render_model(
		self,
		frame: np.ndarray,
		pts2d: np.ndarray,
		z_cam: Optional[np.ndarray] = None,
		mode: Optional[str] = None,
	) -> np.ndarray:
		"""Despacha el render según modo: points, wireframe o solid (auto por defecto)."""
		active = (mode or self.render_mode or 'auto').lower()
		if active == 'points':
			return self.draw_solid(frame, pts2d, faces=None, z_cam=np.zeros((len(pts2d),), np.float32))
		if active == 'wireframe':
			return self.draw_wireframe(frame, pts2d, edges=self.edges, z_cam=z_cam)
		if active == 'solid':
			return self.draw_solid(frame, pts2d, self.faces, z_cam)
		# auto: preferir sólido si hay caras, luego wireframe, luego puntos
		if self.faces is not None and self.faces.size > 0:
			return self.draw_solid(frame, pts2d, self.faces, z_cam)
		if self.edges:
			return self.draw_wireframe(frame, pts2d, self.edges, z_cam=z_cam)
		return self.draw_solid(frame, pts2d, faces=None, z_cam=np.zeros((len(pts2d),), np.float32))

	def Aply(self) -> np.ndarray:
		"""Estima pose con solvePnP, proyecta el modelo y lo dibuja según render_mode.

		Contrato de BaseFilter: retorna el frame modificado.
		"""
		frame = self.frame
		if frame is None:
			return frame
		# Requiere landmarks
		if not self.landmarks:
			return frame
		lm = self.landmarks[0]

		# Estimar pose de la cabeza
		if not self.Connect_head(frame, lm):
			return frame

		# Aplicar transformación local del modelo (escala + desplazamiento en marco de la cabeza)
		verts_local = (self.vertices_norm * float(self.model_scale)) + self.model_offset.reshape(1, 3)

		# Proyectar el modelo y obtener profundidades
		pts2d, z_cam = self.project_with_depth(
			verts_local, self.rvec, self.tvec, self.camera_matrix
		)

		# Si la mayoría de vértices están detrás (z<=0), empujar el modelo hacia delante adaptativamente
		if z_cam is not None and z_cam.size:
			valid_front = float(np.mean(z_cam > 0))
			if valid_front < 0.2:
				# Empuje adicional y reproyección
				push = 0.05  # metros relativos
				self.model_offset[2] += push
				verts_local = (self.vertices_norm * float(self.model_scale)) + self.model_offset.reshape(1, 3)
				pts2d, z_cam = self.project_with_depth(
					verts_local, self.rvec, self.tvec, self.camera_matrix
				)

		# Renderizar modelo según modo actual
		return self.render_model(frame, pts2d, z_cam)


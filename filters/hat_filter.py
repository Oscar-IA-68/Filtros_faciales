from typing import Any, List
import os

import cv2
import numpy as np

from filters.base_filter import BaseFilter


class HatFilter(BaseFilter):
    """Filtro de sombrero flotante basado en PNG RGBA.

    - Carga la imagen desde assets/sombrero_flotante.png
    - Escala al ancho objetivo
    - Posiciona por encima de la cabeza usando landmarks de FaceMesh
    """

    def __init__(
        self,
        frame,
        landmarks: List[Any],
        target_width_px: int,
        y_offset_px: int = 0,
        png_path: str | None = None,
    ) -> None:
        super().__init__(frame, landmarks)

        # Ruta por defecto al asset
        if png_path is None:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            png_path = os.path.join(base_dir, 'assets', 'sombrero_flotante.png')

        overlay = cv2.imread(png_path, cv2.IMREAD_UNCHANGED)
        if overlay is None:
            raise ValueError(f"No se pudo cargar la imagen PNG del sombrero en: {png_path}")
        if overlay.ndim != 3 or overlay.shape[2] != 4:
            raise ValueError("El sombrero debe ser una imagen RGBA (4 canales) con transparencia")

        self.overlay_rgba: np.ndarray = overlay
        self.target_width_px: int = int(target_width_px)
        self.y_offset_px: int = int(y_offset_px)
        self.x_offset_px: int = 0

    def add_offset_x(self, dx: int):
        self.x_offset_px += int(dx)

    def add_offset_y(self, dy: int):
        """Ajusta el desplazamiento vertical del sombrero.

        Nota: eje Y crece hacia abajo. Valores positivos bajan el sombrero,
        valores negativos lo suben.
        """
        self.y_offset_px += int(dy)

    def _lm_xy(self, img, landmark):
        h, w = img.shape[:2]
        x = int(round(landmark.x * w))
        y = int(round(landmark.y * h))
        x = 0 if x < 0 else (w - 1 if x >= w else x)
        y = 0 if y < 0 else (h - 1 if y >= h else y)
        return x, y

    def _overlay_rgba_on_bgr(self, frame: np.ndarray, rgba: np.ndarray, x: int, y: int) -> None:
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
        blended = alpha * rgb.astype(np.float32) + (1.0 - alpha) * roi.astype(np.float32)
        roi[:] = blended.astype(np.uint8)

    def Aply(self):
        img = self.frame
        if img is None or not self.landmarks:
            return img

        face = self.landmarks[0]
        lms = getattr(face, 'landmark', None)
        if not lms or len(lms) < 10:
            return img

        # Calcular centro entre ojos (indices 33 y 263) y el punto más alto de los landmarks (aprox cabeza)
        try:
            left_idx, right_idx = 33, 263
            x1, y1 = self._lm_xy(img, lms[left_idx])
            x2, y2 = self._lm_xy(img, lms[right_idx])
            cx = (x1 + x2) // 2
            # top de la cara (mínimo y en landmarks)
            ys = [self._lm_xy(img, lm)[1] for lm in lms]
            y_top = min(ys)
        except Exception:
            return img

        # Escalar sombrero a ancho objetivo
        oh, ow = self.overlay_rgba.shape[:2]
        scale = self.target_width_px / float(ow)
        new_w = max(1, int(round(ow * scale)))
        new_h = max(1, int(round(oh * scale)))
        hat_resized = cv2.resize(self.overlay_rgba, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Posicionar por encima de la cabeza: colocar base del sombrero ligeramente por encima de y_top
        x = cx + self.x_offset_px - new_w // 2
        # Coloca el sombrero con su parte inferior a (y_top + y_offset_px)
        y_base = y_top + self.y_offset_px
        y = y_base - new_h

        self._overlay_rgba_on_bgr(img, hat_resized, x, y)
        return img



import os
import cv2

try:
	from dotenv import load_dotenv
except ImportError:
	load_dotenv = None

from camera_manager import CamaraManager
from face_detector import FaceDetector
from filters.filter_Pipeline import FilterPipeline
from filters.mustache_filter import MustacheFilter
from filters.eye_filter import EyeFilter
from filters.hat_filter import HatFilter
from filters.filtro3d import Filtro3d, DrawParams


def build_pipeline(frame, landmarks):
	pipeline = FilterPipeline()

	mustache = MustacheFilter(
		frame,
		landmarks,
		png_path=os.path.join("assets", "mostachos", "mostacho_oscuro.png"),
		target_width_px=160,
		y_offset_px=10,
		asset_paths=[
			os.path.join("assets", "mostachos", "mostacho_oscuro.png"),
			os.path.join("assets", "mostachos", "mostacho_poblado.png"),
		],
	)
	# EyeFilter usa lentes.png por defecto si no pasas png_path
	eye = EyeFilter(
		frame,
		landmarks,
		png_path=os.path.join("assets", "lentes.png"),
		scale_factor=2.0,
		y_offset_ratio=0.05,
	)
	hat = HatFilter(
		frame,
		landmarks,
		target_width_px=260,
		y_offset_px=-20,
		png_path=os.path.join("assets", "sombrero_flotante.png"),
	)
	# Intentar crear el filtro 3D (requiere trimesh para GLB)
	f3d = None
	try:
		f3d = Filtro3d(
			frame,
			landmarks,
			model_path=os.path.join("assets", "sphere_orange.glb"),
			draw_params=DrawParams(color=(0, 165, 255), thickness=1, alpha=0.6),
		)
	except Exception as e:
		print("[3D] No se pudo inicializar Filtro3d:", e)

	pipeline.add("mustache", mustache, enabled=True)
	pipeline.add("eye", eye, enabled=False)
	pipeline.add("hat", hat, enabled=False)
	if f3d is not None:
		pipeline.add("3d", f3d, enabled=False)

	refs = {"mustache": mustache, "eye": eye, "hat": hat}
	if f3d is not None:
		refs["3d"] = f3d
	return pipeline, refs


def toggle_filter(pipeline: FilterPipeline, name: str) -> None:
	for it in pipeline.items:
		if it.name == name:
			it.enabled = not it.enabled
			state = "ON" if it.enabled else "OFF"
			print(f"[{name}] {state}")
			return


def main():
	# Cargar configuración local desde .env si python-dotenv está disponible.
	if load_dotenv is not None:
		load_dotenv()

	ip_url = os.getenv("IP_CAM_URL", "").strip() or None

	cam = CamaraManager(ip_url=ip_url)
	detector = FaceDetector(False, 1, True, 0.5, 0.5)

	pipeline = None
	refs = {}

	print("[Controles]")
	print(" q: salir | n: siguiente bigote | a/d: mover bigote izq/der")
	print(" e: toggle lentes | h: toggle sombrero | r: toggle 3D")
	print(" j/k: sombrero arriba/abajo | 1: 3D puntos | 2: 3D wireframe | 3: 3D sólido")
	print(" u/i: 3D más cerca/lejos (Z) | m/,: 3D subir/bajar (Y) | +/-: 3D escala | s: estado 3D")

	while True:
		ok, frame = cam.get_frame()
		if not ok:
			break

		faces = detector.detect(frame)

		if pipeline is None:
			pipeline, refs = build_pipeline(frame, faces)

		# Actualizar contexto en cada filtro
		for f in refs.values():
			f.frame = frame
			f.landmarks = faces

		frame = pipeline.apply(frame, faces)

		cv2.imshow("Filtros Faciales", frame)
		k = cv2.waitKey(1) & 0xFF
		if k == ord('q'):
			break

		# Controles
		if k == ord('n') and "mustache" in refs:
			idx = refs["mustache"].next_asset()
			try:
				total = len(refs["mustache"].assets)
				print(f"[mustache] asset {idx+1}/{total}")
			except Exception:
				pass
		elif k == ord('a') and "mustache" in refs:
			refs["mustache"].add_offset_x(-5)
		elif k == ord('d') and "mustache" in refs:
			refs["mustache"].add_offset_x(+5)
		elif k == ord('e'):
			toggle_filter(pipeline, "eye")
		elif k == ord('h'):
			toggle_filter(pipeline, "hat")
		elif k == ord('j') and "hat" in refs:
			# Subir el sombrero (negativo = hacia arriba)
			refs["hat"].add_offset_y(-5)
		elif k == ord('k') and "hat" in refs:
			# Bajar el sombrero (positivo = hacia abajo)
			refs["hat"].add_offset_y(+5)
		elif k == ord('r') and "3d" in refs:
			toggle_filter(pipeline, "3d")
		elif k == ord('1') and "3d" in refs:
			refs["3d"].set_render_mode("points")
			print("[3D] modo: points")
		elif k == ord('2') and "3d" in refs:
			refs["3d"].set_render_mode("wireframe")
			print("[3D] modo: wireframe")
		elif k == ord('3') and "3d" in refs:
			refs["3d"].set_render_mode("solid")
			print("[3D] modo: solid")
		elif k == ord('u') and "3d" in refs:
			# Acercar (disminuir Z)
			refs["3d"].add_model_offset(dz=-0.01)
			print("[3D] offset Z -= 0.01")
		elif k == ord('i') and "3d" in refs:
			# Alejar (aumentar Z)
			refs["3d"].add_model_offset(dz=+0.01)
			print("[3D] offset Z += 0.01")
		elif k == ord('m') and "3d" in refs:
			# Subir (aumentar Y)
			refs["3d"].add_model_offset(dy=+0.01)
			print("[3D] offset Y += 0.01")
		elif k == ord(',') and "3d" in refs:
			# Bajar (disminuir Y)
			refs["3d"].add_model_offset(dy=-0.01)
			print("[3D] offset Y -= 0.01")
		elif (k == ord('+') or k == ord('=')) and "3d" in refs:
			# Aumentar escala (nota: '=' suele compartir tecla con '+')
			refs["3d"].set_model_scale(getattr(refs["3d"], "model_scale", 1.0) * 1.05)
			print("[3D] escala * 1.05")
		elif k == ord('-') and "3d" in refs:
			# Disminuir escala
			refs["3d"].set_model_scale(getattr(refs["3d"], "model_scale", 1.0) / 1.05)
			print("[3D] escala / 1.05")
		elif k == ord('s') and "3d" in refs:
			m = refs["3d"]
			print(f"[3D] scale={getattr(m,'model_scale',None):.3f} offset={getattr(m,'model_offset',None)} mode={getattr(m,'render_mode','auto')}")

	cam.release()
	cv2.destroyAllWindows()


if __name__ == "__main__":
	main()


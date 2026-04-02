from dataclasses import dataclass
from typing import List


@dataclass
class FilterItem:
    name: str
    instance: object
    enabled: bool = True

class FilterPipeline:
    """Pipeline de filtros aplicados en orden.

    - El último filtro de la lista se dibuja encima (Z-order natural por orden).
    - Cada filtro debe exponer .frame, .landmarks y un método .Aply() que retorna el frame.
    """

    def __init__(self) -> None:
        self.items: List[FilterItem] = []

    def add(self, name: str, instance: object, enabled: bool = True) -> FilterItem:
        """Crea un FilterItem y lo agrega a la lista en la última posición."""
        item = FilterItem(name=name, instance=instance, enabled=enabled)
        self.items.append(item)
        return item

    def set_enabled(self, name: str, enabled: bool) -> bool:
        """Enciende o apaga un filtro por nombre. Retorna True si lo encontró y cambió."""
        for it in self.items:
            if it.name == name:
                it.enabled = bool(enabled)
                return True
        return False

    def apply(self, frame, landmarks):
        """Aplica todos los filtros habilitados en orden sobre el mismo frame.

        El resultado del filtro i se usa como entrada para el filtro i+1, por lo que
        el último filtro en self.items es el que queda encima visualmente.
        """
        current = frame
        for it in self.items:
            if not it.enabled:
                continue
            f = it.instance
            # Actualizar contexto común si existe
            if hasattr(f, 'frame'):
                setattr(f, 'frame', current)
            if hasattr(f, 'landmarks'):
                setattr(f, 'landmarks', landmarks)

            # Ejecutar el filtro
            if hasattr(f, 'Aply') and callable(getattr(f, 'Aply')):
                out = f.Aply()
                if out is not None:
                    current = out
            else:
                # Soporte opcional por si el filtro es callable(frame, landmarks)
                try:
                    out = f(current, landmarks)
                    if out is not None:
                        current = out
                except Exception:
                    # Ignorar si no cumple contrato
                    pass
        return current

    def move(self, name: str, new_index: int) -> bool:
        """Mueve un filtro a una nueva posición para controlar el Z-order.

        new_index se clampa entre 0 y len(items)-1. Retorna True si movió algo.
        """
        if not self.items:
            return False
        idx = next((i for i, it in enumerate(self.items) if it.name == name), -1)
        if idx < 0:
            return False
        item = self.items.pop(idx)
        # Clamp del índice
        new_index = max(0, min(new_index, len(self.items)))
        self.items.insert(new_index, item)
        return True
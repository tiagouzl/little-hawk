# engine/__init__.py
import os

from .engine import MultiLayerEngine

try:
    from .onnx_engine import OnnxEngine, is_onnx_enabled

    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False

    def is_onnx_enabled():
        return False


def get_engine(*args, **kwargs):
    """Factory: ONNX 30L validado 600 steps diff 1.5e-04, 1.21× vs NumPy (91 vs 110 ms, OMP=1)

    Evicção: LITTLE_HAWK_EVICTION=nexus ativa filtro top-k + sorteio uniforme (D),
    caso contrário FIFO. ONNX ainda não tem evicção Nexus (usa FIFO).

    npz_path: caminho dos pesos usado pelo export ONNX; é consumido aqui
    para o modo NumPy não repassar ao MultiLayerEngine (evita TypeError).
    """
    npz_path = kwargs.pop("npz_path", "little_hawk_weights.npz")
    if HAS_ONNX and is_onnx_enabled():
        if kwargs.get("n_kv_heads") is not None:
            raise RuntimeError(
                "GQA nativo (n_kv_heads) não é suportado pelo backend ONNX; "
                "desative LITTLE_HAWK_ONNX para usar o caminho NumPy"
            )
        # Usa cache 512 com position freeze validado (engine/torch_model.py:53)
        return OnnxEngine(npz_path=npz_path)
    eviction = kwargs.pop("eviction", None)
    if eviction is None:
        eviction = os.getenv("LITTLE_HAWK_EVICTION", "fifo")
    if eviction not in ("fifo", "nexus", "nexus-salience"):
        eviction = "fifo"
    return MultiLayerEngine(*args, eviction=eviction, **kwargs)


__all__ = ["MultiLayerEngine", "OnnxEngine", "get_engine", "is_onnx_enabled"]
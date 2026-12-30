"""chessvision: lighting-robust, occlusion-aware physical chessboard move verification."""
from .geometry import BoardGeometry
from .inference import MoveInferer, MoveResult
from .model import SquareModel
from .session import VisionSession

__all__ = ["BoardGeometry", "SquareModel", "MoveInferer", "MoveResult", "VisionSession"]

"""Runtime detection of installed core and optional graphics/scientific libraries."""

from __future__ import annotations

import importlib.metadata
import importlib.util

_DETECTED_CANDIDATES: tuple[tuple[str, str], ...] = (
    # Core
    ("numpy", "numpy"),
    ("PIL", "Pillow"),
    ("scipy", "scipy"),
    ("skimage", "scikit-image"),
    ("coloraide", "coloraide"),
    ("opensimplex", "opensimplex"),
    ("shapely", "shapely"),
    ("svgpathtools", "svgpathtools"),
    ("networkx", "networkx"),
    ("freetype", "freetype-py"),
    ("bdfparser", "bdfparser"),
    ("rectpack", "rectpack"),
    ("pytweening", "pytweening"),
    ("imageio", "imageio"),
    ("matplotlib", "matplotlib"),
    ("orjson", "orjson"),
    # Extended [full]
    ("cv2", "opencv-python-headless"),
    ("skia", "skia-python"),
    ("resvg_py", "resvg-py"),
    ("sklearn", "scikit-learn"),
    ("glm", "pyglm"),
    ("pymunk", "pymunk"),
    ("numba", "numba"),
    ("pyfastnoiselite", "pyfastnoiselite"),
    # 3D [3d]
    ("moderngl", "moderngl"),
    ("trimesh", "trimesh"),
)


def detect_available_libs() -> dict[str, str]:
    """Return mapping of import_name -> installed version for every available library."""
    found: dict[str, str] = {}
    for import_name, dist_name in _DETECTED_CANDIDATES:
        if importlib.util.find_spec(import_name) is None:
            continue
        try:
            ver = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            ver = "installed"
        found[import_name] = ver
    return found

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


class Perturbation:

    def __init__(self):
        self.available_methods = {
            "gaussian": self._gaussian_perturbation,
            "scaling": self._scaling_perturbation,
            "rotation": self._rotation_perturbation,
        }

        self.default_params = {
            "gaussian": {"mean": 0, "std": 3, "scale": 1.5},
            "scaling": {"scale_factor": 1.2},
            "rotation": {"angle": np.pi / 18},
        }

    def _gaussian_perturbation(
        self,
        segment: List[Tuple[float, float]],
        mean: float = 0,
        std: float = 3,
        scale: float = 1.5,
    ) -> List[Tuple[float, float]]:
        new_segment = []
        for point in segment:
            x, y = point
            new_x = x + np.random.normal(mean, std) * scale
            new_y = y + np.random.normal(mean, std) * scale
            new_segment.append((new_x, new_y))
        return new_segment

    def _scaling_perturbation(
        self, segment: List[Tuple[float, float]], scale_factor: float = 1.2
    ) -> List[Tuple[float, float]]:
        new_segment = []
        for point in segment:
            x, y = point
            new_x = x * scale_factor
            new_y = y * scale_factor
            new_segment.append((new_x, new_y))
        return new_segment

    def _rotation_perturbation(
        self, segment: List[Tuple[float, float]], angle: float = np.pi / 18
    ) -> List[Tuple[float, float]]:
        new_segment = []
        cos_angle = np.cos(angle)
        sin_angle = np.sin(angle)
        for point in segment:
            x, y = point
            new_x = x * cos_angle - y * sin_angle
            new_y = x * sin_angle + y * cos_angle
            new_segment.append((new_x, new_y))
        return new_segment

    def apply(
        self,
        segment: List[Tuple[float, float]],
        methods: List[str] = None,
        params: Dict[str, Dict[str, Any]] = None,
    ) -> List[Tuple[float, float]]:
        if methods is None:
            methods = ["gaussian"]

        if params is None:
            params = {}

        result = segment.copy()

        for method in methods:
            if method not in self.available_methods:
                raise ValueError(
                    f"Method '{method}' not found. Available methods: {list(self.available_methods.keys())}"
                )

            method_params = self.default_params.get(method, {}).copy()
            if method in params:
                method_params.update(params[method])

            result = self.available_methods[method](result, **method_params)

        return result

    def get_available_methods(self) -> List[str]:
        return list(self.available_methods.keys())

    def get_default_params(
        self, method: Optional[str] = None
    ) -> Union[Dict[str, Dict[str, Any]], Dict[str, Any]]:
        if method is None:
            return self.default_params

        if method not in self.available_methods:
            raise ValueError(
                f"Method '{method}' not found. Available methods: {list(self.available_methods.keys())}"
            )

        return self.default_params[method]

_perturbation = Perturbation()

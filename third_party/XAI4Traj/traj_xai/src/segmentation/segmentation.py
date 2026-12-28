import random
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from rdp import rdp


class Segmentation:

    def __init__(self):
        self.available_methods = {
            "rdp": self._rdp_segmentation,
            "random": self._random_segmentation,
            "sliding_window": self._sliding_window_segmentation,
            "mdl": self._mdl_segmentation,
        }

        self.default_params = {
            "rdp": {"epsilon": 0.005},
            "random": {"num_segments": 4},
            "sliding_window": {"step": 5, "percentage": 5},
            "mdl": {"epsilon": 0.8},
        }

    def _rdp_segmentation(
        self, traj: List[Tuple[float, float]], epsilon: float = 0.005
    ) -> List[List[Tuple[float, float]]]:
        try:
            reduced_points = rdp(traj, epsilon=epsilon)

            reduced_points_set = set(map(tuple, reduced_points))

            segments = []
            current_segment = []

            last_used_index = -1

            for i, point in enumerate(traj):
                current_segment.append(point)

                if tuple(point) in reduced_points_set and i > last_used_index:
                    segments.append(current_segment)
                    current_segment = []
                    last_used_index = (
                        i
                    )

            if current_segment:
                segments.append(current_segment)

            return segments
        except Exception as e:
            print(f"Error: {e}")
            return []

    def _random_segmentation(
        self, traj: List[Tuple[float, float]], num_segments: int = 4
    ) -> List[List[Tuple[float, float]]]:
        if len(traj) <= num_segments:
            return [[point] for point in traj]

        indices = sorted(random.sample(range(1, len(traj)), num_segments - 1))
        segments = [traj[i:j] for i, j in zip([0] + indices, indices + [len(traj)])]
        return segments

    def _sliding_window_segmentation(
        self, traj: List[Tuple[float, float]], step: int = 5, percentage: float = 5
    ) -> List[List[Tuple[float, float]]]:
        if not 0 < percentage <= 100:
            raise ValueError("Percentage must be between 0 and 100.")

        window_size = max(1, int((percentage / 100) * len(traj)))
        segments = [
            traj[i : i + window_size]
            for i in range(0, len(traj) - window_size + 1, step)
        ]
        return segments

    @staticmethod
    def _mdl_cost(segment: List[Tuple[float, float]]) -> float:
        if len(segment) < 2:
            return float("inf")

        start, end = segment[0], segment[-1]
        segment_array = np.array(segment)
        line = np.array(end) - np.array(start)

        if np.linalg.norm(line) == 0:
            return float("inf")

        normalized_line = line / np.linalg.norm(line)
        projections = np.dot(segment_array - start, normalized_line)
        reconstruction = start + np.outer(projections, normalized_line)
        error = np.linalg.norm(segment_array - reconstruction, axis=1).sum()

        return error

    def _mdl_segmentation(
        self, traj: List[Tuple[float, float]], epsilon: float = 0.8
    ) -> List[List[Tuple[float, float]]]:
        segments = []
        current_segment = [traj[0]]

        for i in range(1, len(traj)):
            current_segment.append(traj[i])
            if self._mdl_cost(current_segment) > epsilon:
                segments.append(current_segment[:-1])
                current_segment = [traj[i]]

        if current_segment:
            segments.append(current_segment)

        return segments

    def apply(
        self,
        traj: List[Tuple[float, float]],
        method: str = "rdp",
        params: Dict[str, Any] = None,
    ) -> List[List[Tuple[float, float]]]:
        if method not in self.available_methods:
            raise ValueError(
                f"Method '{method}' not found. Available methods: {list(self.available_methods.keys())}"
            )

        method_params = self.default_params.get(method, {}).copy()
        if params is not None:
            method_params.update(params)

        return self.available_methods[method](traj, **method_params)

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
    
_segmenter = Segmentation()

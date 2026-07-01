import numpy as np
from typing import Union, Optional, Tuple

from timm.layers import to_2tuple

from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary, is_bbox_intersecting_image
from trackit.core.operator.numpy.bbox.format import bbox_xyxy_to_cxcywh, bbox_cxcywh_to_xyxy
from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.utils.siamfc_cropping import get_siamfc_cropping_params
from . import CroppingParameterProvider


def _adjust_bbox_size(bounding_box: np.ndarray, min_wh: np.ndarray):
    bounding_box = bbox_xyxy_to_cxcywh(bounding_box)
    bounding_box[2:4] = np.maximum(bounding_box[2:4], min_wh)
    return bbox_cxcywh_to_xyxy(bounding_box)


class SiamFCCroppingParameterSimpleProvider(CroppingParameterProvider):
    def __init__(self,
                 area_factor: float,
                 min_object_size: Optional[Union[Tuple[float, float], float]] = None,
                 large_object_size_ratio_threshold: Optional[float] = None,
                 large_object_area_ratio_threshold: Optional[float] = None,
                 large_object_exit_size_ratio_threshold: Optional[float] = None,
                 large_object_exit_area_ratio_threshold: Optional[float] = None,
                 large_object_area_factor: Optional[float] = None,
                 global_local_enabled: bool = False,
                 small_object_size_ratio_threshold: Optional[float] = None,
                 small_object_area_ratio_threshold: Optional[float] = None,
                 coarse_to_fine_enabled: bool = False,
                 coarse_to_fine_size_ratio_threshold: Optional[float] = None,
                 coarse_to_fine_area_ratio_threshold: Optional[float] = None,
                 coarse_to_fine_large_object_enabled: bool = False,
                 coarse_to_fine_large_object_size_ratio_threshold: Optional[float] = None,
                 coarse_to_fine_large_object_area_ratio_threshold: Optional[float] = None,
                 coarse_to_fine_area_factor: Optional[float] = None,
                 coarse_to_fine_trigger_score_threshold: Optional[float] = None,
                 coarse_to_fine_replace_score_margin: float = 0.):
        self.area_factor = area_factor
        self.cached_bbox = np.empty((4,), dtype=float)
        self.cached_image_size = None
        self.large_object_mode = False

        if min_object_size is not None:
            min_object_size = to_2tuple(min_object_size)
            min_object_size = np.array(min_object_size, dtype=float)
        self.min_object_size = min_object_size

        self.large_object_size_ratio_threshold = large_object_size_ratio_threshold
        self.large_object_area_ratio_threshold = large_object_area_ratio_threshold
        self.large_object_exit_size_ratio_threshold = large_object_exit_size_ratio_threshold
        self.large_object_exit_area_ratio_threshold = large_object_exit_area_ratio_threshold
        self.large_object_area_factor = large_object_area_factor
        self.global_local_enabled = global_local_enabled
        self.small_object_size_ratio_threshold = small_object_size_ratio_threshold
        self.small_object_area_ratio_threshold = small_object_area_ratio_threshold
        self.coarse_to_fine_enabled = coarse_to_fine_enabled
        self.coarse_to_fine_size_ratio_threshold = coarse_to_fine_size_ratio_threshold
        self.coarse_to_fine_area_ratio_threshold = coarse_to_fine_area_ratio_threshold
        self.coarse_to_fine_large_object_enabled = coarse_to_fine_large_object_enabled
        self.coarse_to_fine_large_object_size_ratio_threshold = coarse_to_fine_large_object_size_ratio_threshold
        self.coarse_to_fine_large_object_area_ratio_threshold = coarse_to_fine_large_object_area_ratio_threshold
        self.coarse_to_fine_area_factor = coarse_to_fine_area_factor
        self.coarse_to_fine_trigger_score_threshold = coarse_to_fine_trigger_score_threshold
        self.coarse_to_fine_replace_score_margin = coarse_to_fine_replace_score_margin

    def initialize(self, bbox: np.ndarray):
        assert bbox_is_valid(bbox)
        self.cached_bbox[:] = bbox
        self.cached_image_size = None
        self.large_object_mode = False

    @staticmethod
    def _is_large_by_threshold(size_ratio: float, area_ratio: float,
                               size_threshold: Optional[float], area_threshold: Optional[float]) -> bool:
        is_large = False
        if size_threshold is not None and size_ratio >= size_threshold:
            is_large = True
        if area_threshold is not None and area_ratio >= area_threshold:
            is_large = True
        return is_large

    @staticmethod
    def _is_small_by_threshold(size_ratio: float, area_ratio: float,
                               size_threshold: Optional[float], area_threshold: Optional[float]) -> bool:
        if size_threshold is None and area_threshold is None:
            return False

        is_small = True
        if size_threshold is not None and size_ratio > size_threshold:
            is_small = False
        if area_threshold is not None and area_ratio > area_threshold:
            is_small = False
        return is_small

    def _get_effective_area_factor(self, bbox: np.ndarray, image_size: Optional[np.ndarray],
                                   default_area_factor: float) -> float:
        if image_size is None:
            return default_area_factor

        if self.large_object_area_factor is None:
            return default_area_factor

        if self.large_object_size_ratio_threshold is None and self.large_object_area_ratio_threshold is None:
            return default_area_factor

        image_w = float(image_size[0])
        image_h = float(image_size[1])

        bbox_w = float(bbox[2] - bbox[0])
        bbox_h = float(bbox[3] - bbox[1])

        if bbox_w <= 0 or bbox_h <= 0 or image_w <= 0 or image_h <= 0:
            return default_area_factor

        size_ratio = max(bbox_w / image_w, bbox_h / image_h)
        area_ratio = (bbox_w * bbox_h) / (image_w * image_h)

        if self.large_object_mode:
            exit_size_threshold = self.large_object_exit_size_ratio_threshold
            exit_area_threshold = self.large_object_exit_area_ratio_threshold
            if exit_size_threshold is None:
                exit_size_threshold = self.large_object_size_ratio_threshold
            if exit_area_threshold is None:
                exit_area_threshold = self.large_object_area_ratio_threshold

            if self._is_small_by_threshold(size_ratio, area_ratio,
                                           exit_size_threshold, exit_area_threshold):
                self.large_object_mode = False
        else:
            if self._is_large_by_threshold(size_ratio, area_ratio,
                                           self.large_object_size_ratio_threshold,
                                           self.large_object_area_ratio_threshold):
                self.large_object_mode = True

        return self.large_object_area_factor if self.large_object_mode else default_area_factor

    def should_use_global_search(self, image_size: Optional[np.ndarray] = None) -> bool:
        if not self.global_local_enabled:
            return False
        if image_size is None:
            image_size = self.cached_image_size
        if image_size is None:
            return False

        bbox = self.cached_bbox
        image_w = float(image_size[0])
        image_h = float(image_size[1])
        bbox_w = float(bbox[2] - bbox[0])
        bbox_h = float(bbox[3] - bbox[1])
        if bbox_w <= 0 or bbox_h <= 0 or image_w <= 0 or image_h <= 0:
            return False

        size_ratio = max(bbox_w / image_w, bbox_h / image_h)
        area_ratio = (bbox_w * bbox_h) / (image_w * image_h)
        is_small = True
        if self.small_object_size_ratio_threshold is not None and size_ratio > self.small_object_size_ratio_threshold:
            is_small = False
        if self.small_object_area_ratio_threshold is not None and area_ratio > self.small_object_area_ratio_threshold:
            is_small = False
        return is_small

    def should_use_coarse_to_fine(self, image_size: Optional[np.ndarray] = None) -> bool:
        if not self.coarse_to_fine_enabled:
            return False
        if image_size is None:
            image_size = self.cached_image_size
        if image_size is None:
            return False
        if self._is_bbox_small(self.cached_bbox, image_size,
                               self.coarse_to_fine_size_ratio_threshold,
                               self.coarse_to_fine_area_ratio_threshold):
            return True
        if self.coarse_to_fine_large_object_enabled:
            return self._is_bbox_large(self.cached_bbox, image_size,
                                       self.coarse_to_fine_large_object_size_ratio_threshold,
                                       self.coarse_to_fine_large_object_area_ratio_threshold)
        return False

    def get_coarse_to_fine_area_factor(self) -> Optional[float]:
        return self.coarse_to_fine_area_factor

    def get_coarse_to_fine_trigger_score_threshold(self) -> Optional[float]:
        return self.coarse_to_fine_trigger_score_threshold

    def get_coarse_to_fine_replace_score_margin(self) -> float:
        return self.coarse_to_fine_replace_score_margin

    @staticmethod
    def _is_bbox_small(bbox: np.ndarray, image_size: np.ndarray,
                       size_threshold: Optional[float], area_threshold: Optional[float]) -> bool:
        if size_threshold is None and area_threshold is None:
            return False

        image_w = float(image_size[0])
        image_h = float(image_size[1])
        bbox_w = float(bbox[2] - bbox[0])
        bbox_h = float(bbox[3] - bbox[1])
        if bbox_w <= 0 or bbox_h <= 0 or image_w <= 0 or image_h <= 0:
            return False

        size_ratio = max(bbox_w / image_w, bbox_h / image_h)
        area_ratio = (bbox_w * bbox_h) / (image_w * image_h)
        return SiamFCCroppingParameterSimpleProvider._is_small_by_threshold(
            size_ratio, area_ratio, size_threshold, area_threshold)

    @staticmethod
    def _is_bbox_large(bbox: np.ndarray, image_size: np.ndarray,
                       size_threshold: Optional[float], area_threshold: Optional[float]) -> bool:
        if size_threshold is None and area_threshold is None:
            return False

        image_w = float(image_size[0])
        image_h = float(image_size[1])
        bbox_w = float(bbox[2] - bbox[0])
        bbox_h = float(bbox[3] - bbox[1])
        if bbox_w <= 0 or bbox_h <= 0 or image_w <= 0 or image_h <= 0:
            return False

        size_ratio = max(bbox_w / image_w, bbox_h / image_h)
        area_ratio = (bbox_w * bbox_h) / (image_w * image_h)
        return SiamFCCroppingParameterSimpleProvider._is_large_by_threshold(
            size_ratio, area_ratio, size_threshold, area_threshold)

    def get_for_bbox(self, bbox: np.ndarray, output_image_size: np.ndarray,
                     image_size: Optional[np.ndarray] = None, area_factor: float | None = None):
        bbox = bbox.copy()
        default_area_factor = area_factor if area_factor is not None else self.area_factor

        if image_size is None:
            image_size = self.cached_image_size

        effective_area_factor = self._get_effective_area_factor(bbox, image_size, default_area_factor)

        if self.min_object_size is not None:
            bbox = _adjust_bbox_size(bbox, self.min_object_size)

        cropping_params = get_siamfc_cropping_params(bbox, effective_area_factor, output_image_size)
        return cropping_params

    def get(self, output_image_size: np.ndarray, image_size: Optional[np.ndarray] = None,
            area_factor: float | None = None):
        return self.get_for_bbox(self.cached_bbox, output_image_size, image_size, area_factor)

    def update(self, predicted_confidence: Optional[float], predicted_bbox: np.ndarray, image_size: np.ndarray):
        assert image_size[0] > 0 and image_size[1] > 0

        predicted_bbox = bbox_clip_to_image_boundary(predicted_bbox, image_size)
        if not bbox_is_valid(predicted_bbox):
            return
        if not is_bbox_intersecting_image(predicted_bbox, image_size):
            return

        self.cached_bbox[:] = predicted_bbox
        self.cached_image_size = np.asarray(image_size, dtype=float)

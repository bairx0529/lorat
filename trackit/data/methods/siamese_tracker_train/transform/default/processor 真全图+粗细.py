import numpy as np
import torch
import torch.nn.functional as F
from dataclasses import dataclass, field

from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary_
from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.utils.siamfc_cropping import prepare_siamfc_cropping_with_augmentation, apply_siamfc_cropping, \
    apply_siamfc_cropping_to_boxes
from typing import Optional, Sequence, Mapping
from trackit.data.utils.collation_helper import collate_element_as_torch_tensor, collate_element_as_np_array
from trackit.data.protocol.train_input import TrainData
from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
from trackit.data import MainProcessDataPipeline
from trackit.core.runtime.metric_logger import get_current_metric_logger

from ..._types import SiameseTrainingPair, SOTFrameInfo
from .. import SiameseTrackerTrain_DataTransform
from .augmentation import AugmentationPipeline
from .plugin import ExtraTransform, ExtraTransform_DataCollector


@dataclass(frozen=True)
class SiamFCCroppingParameter:
    output_size: np.ndarray
    area_factor: float
    scale_jitter_factor: float = 0.
    translation_jitter_factor: float = 0.
    output_min_object_size_in_pixel: np.ndarray = field(default_factory=lambda: np.array((0., 0.)))
    output_min_object_size_in_ratio: float = 0.
    output_max_object_size_in_pixel: np.ndarray = field(
        default_factory=lambda: np.array((float("inf"), float("inf"))))
    output_max_object_size_in_ratio: float = 1.
    interpolation_mode: str = 'bilinear'
    interpolation_align_corners: bool = False

    large_object_size_ratio_threshold: Optional[float] = None
    large_object_area_ratio_threshold: Optional[float] = None
    large_object_area_factor: Optional[float] = None
    large_object_full_image_search: bool = False


@dataclass(frozen=True)
class GlobalLocalSearchParameter:
    enabled: bool = False
    small_object_size_ratio_threshold: Optional[float] = None
    small_object_area_ratio_threshold: Optional[float] = None


@dataclass(frozen=True)
class CoarseSearchTrainingParameter:
    enabled: bool = False
    probability: float = 0.
    small_object_size_ratio_threshold: Optional[float] = None
    small_object_area_ratio_threshold: Optional[float] = None
    coarse_area_factor: Optional[float] = None
    coarse_area_factor_range: Optional[Sequence[float]] = None


class SiamTrackerTrainingPairProcessor(SiameseTrackerTrain_DataTransform):
    def __init__(self,
                 template_siamfc_cropping_parameter: SiamFCCroppingParameter,
                 search_region_siamfc_cropping_parameter: SiamFCCroppingParameter,
                 augmentation_pipeline: AugmentationPipeline,
                 static_image_augmentation_pipeline: AugmentationPipeline,
                 norm_stats_dataset_name: str,
                 global_local_search_parameter: GlobalLocalSearchParameter = GlobalLocalSearchParameter(),
                 coarse_search_training_parameter: CoarseSearchTrainingParameter = CoarseSearchTrainingParameter(),
                 additional_processors: Optional[Sequence[ExtraTransform]] = None,
                 visualize: bool = False):
        self.template_siamfc_cropping = SiamFCCropping(template_siamfc_cropping_parameter)
        self.search_region_siamfc_cropping = SiamFCCropping(search_region_siamfc_cropping_parameter)

        self.augmentation_pipeline = augmentation_pipeline
        self.static_image_augmentation_pipeline = static_image_augmentation_pipeline
        self.additional_processors = additional_processors

        self.image_normalize_transform_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)
        self.norm_stats_dataset_name = norm_stats_dataset_name
        self.global_local_search_parameter = global_local_search_parameter
        self.coarse_search_training_parameter = coarse_search_training_parameter
        self.visualize = visualize

    def __call__(self, training_pair: SiameseTrainingPair, rng_engine: np.random.Generator):
        context = {'is_positive': training_pair.is_positive,
                   'z_bbox': training_pair.template.object_bbox,
                   'x_bbox': training_pair.search.object_bbox}

        image_decoding_cache = {}
        _decode_image_with_cache('z', training_pair.template, image_decoding_cache, context)
        _decode_image_with_cache('x', training_pair.search, image_decoding_cache, context)

        assert self.template_siamfc_cropping.prepare('z', rng_engine, context)
        if not self.search_region_siamfc_cropping.prepare(
                'x', rng_engine, context, self.coarse_search_training_parameter):
            return None

        is_positive = training_pair.is_positive
        is_same_image = len(image_decoding_cache) == 1
        del image_decoding_cache

        self.template_siamfc_cropping.do('z', context)
        self.search_region_siamfc_cropping.do('x', context)
        self._prepare_global_search_region(context)

        self._do_augmentation(context, rng_engine, is_same_image)

        _bbox_clip_to_image_boundary_(context['z_cropped_bbox'], context['z_cropped_image'])
        _bbox_clip_to_image_boundary_(context['x_cropped_bbox'], context['x_cropped_image'])

        self.image_normalize_transform_(context['z_cropped_image'])
        self.image_normalize_transform_(context['x_cropped_image'])
        if 'x_global_image' in context:
            self.image_normalize_transform_(context['x_global_image'])

        data = {}

        if self.additional_processors is not None:
            for processor in self.additional_processors:
                processor(training_pair, context, data, rng_engine)

        data['z_cropped_image'] = context['z_cropped_image']
        data['x_cropped_image'] = context['x_cropped_image']
        if 'x_global_image' in context:
            data['x_global_image'] = context['x_global_image']
            data['x_global_valid'] = context['x_global_valid']

        data['is_positive'] = is_positive

        if self.visualize:
            from trackit.data.context.worker import get_current_worker_info
            from .visualization import visualize_siam_tracker_training_pair_processor
            output_path = get_current_worker_info().get_output_path()
            if output_path is not None:
                visualize_siam_tracker_training_pair_processor(output_path, training_pair, context,
                                                               self.norm_stats_dataset_name)

        return data

    def _do_augmentation(self, context: dict, rng_engine: np.random.Generator, is_same_image: bool):
        from .augmentation import AnnotatedImage
        augmentation_context = {'template': [AnnotatedImage(context['z_cropped_image'], context['z_cropped_bbox'])],
                                'search_region': [
                                    AnnotatedImage(context['x_cropped_image'], context['x_cropped_bbox'])]}

        if is_same_image:
            self.static_image_augmentation_pipeline(augmentation_context, rng_engine)
        else:
            self.augmentation_pipeline(augmentation_context, rng_engine)

        context['z_cropped_image'] = augmentation_context['template'][0].image
        context['z_cropped_bbox'] = augmentation_context['template'][0].bbox

        context['x_cropped_image'] = augmentation_context['search_region'][0].image
        context['x_cropped_bbox'] = augmentation_context['search_region'][0].bbox

    def _prepare_global_search_region(self, context: dict):
        global_local_param = self.global_local_search_parameter
        if not global_local_param.enabled:
            return

        image = context['x_image']
        bbox = context['x_bbox']
        output_size = self.search_region_siamfc_cropping.siamfc_cropping_parameter.output_size
        context['x_global_image'] = _resize_image(image, output_size).div(255.)
        context['x_global_valid'] = _is_small_object(
            bbox, image,
            global_local_param.small_object_size_ratio_threshold,
            global_local_param.small_object_area_ratio_threshold)


def _bbox_clip_to_image_boundary_(bbox: np.ndarray, image: torch.Tensor):
    h, w = image.shape[-2:]
    bbox_clip_to_image_boundary_(bbox, np.array((w, h)))
    assert bbox_is_valid(bbox), f'bbox:\n{bbox}\nimage_size:\n{image.shape}'


def _resize_image(image: torch.Tensor, output_size: np.ndarray) -> torch.Tensor:
    output_h, output_w = int(output_size[1]), int(output_size[0])
    return F.interpolate(image.unsqueeze(0), size=(output_h, output_w), mode='bilinear',
                         align_corners=False).squeeze(0)


def _is_small_object(bbox: np.ndarray, image: torch.Tensor,
                     size_threshold: Optional[float], area_threshold: Optional[float]) -> bool:
    if size_threshold is None and area_threshold is None:
        return False

    h, w = image.shape[-2:]
    image_w = float(w)
    image_h = float(h)
    bbox_w = float(bbox[2] - bbox[0])
    bbox_h = float(bbox[3] - bbox[1])

    if bbox_w <= 0 or bbox_h <= 0 or image_w <= 0 or image_h <= 0:
        return False

    size_ratio = max(bbox_w / image_w, bbox_h / image_h)
    area_ratio = (bbox_w * bbox_h) / (image_w * image_h)

    is_small = True
    if size_threshold is not None and size_ratio > size_threshold:
        is_small = False
    if area_threshold is not None and area_ratio > area_threshold:
        is_small = False
    return is_small


class SiamFCCropping:
    def __init__(self, siamfc_cropping_parameter: SiamFCCroppingParameter):
        self.siamfc_cropping_parameter = siamfc_cropping_parameter

    def _get_object_ratios(self, bbox: np.ndarray, image: torch.Tensor):
        h, w = image.shape[-2:]
        image_w = float(w)
        image_h = float(h)
        bbox_w = float(bbox[2] - bbox[0])
        bbox_h = float(bbox[3] - bbox[1])

        if bbox_w <= 0 or bbox_h <= 0 or image_w <= 0 or image_h <= 0:
            return None, None

        size_ratio = max(bbox_w / image_w, bbox_h / image_h)
        area_ratio = (bbox_w * bbox_h) / (image_w * image_h)
        return size_ratio, area_ratio

    @staticmethod
    def _is_large_object(size_ratio: float, area_ratio: float,
                         size_threshold: Optional[float], area_threshold: Optional[float]) -> bool:
        is_large = False
        if size_threshold is not None and size_ratio >= size_threshold:
            is_large = True
        if area_threshold is not None and area_ratio >= area_threshold:
            is_large = True
        return is_large

    @staticmethod
    def _is_small_object_by_ratio(size_ratio: float, area_ratio: float,
                                  size_threshold: Optional[float], area_threshold: Optional[float]) -> bool:
        if size_threshold is None and area_threshold is None:
            return False

        is_small = True
        if size_threshold is not None and size_ratio > size_threshold:
            is_small = False
        if area_threshold is not None and area_ratio > area_threshold:
            is_small = False
        return is_small

    def _get_effective_area_factor(self, bbox: np.ndarray, image: torch.Tensor,
                                   rng_engine: np.random.Generator,
                                   coarse_search_parameter: Optional[CoarseSearchTrainingParameter] = None) -> float:
        area_factor = self.siamfc_cropping_parameter.area_factor

        size_ratio, area_ratio = self._get_object_ratios(bbox, image)
        if size_ratio is None or area_ratio is None:
            return area_factor

        size_th = self.siamfc_cropping_parameter.large_object_size_ratio_threshold
        area_th = self.siamfc_cropping_parameter.large_object_area_ratio_threshold
        large_area_factor = self.siamfc_cropping_parameter.large_object_area_factor

        if large_area_factor is not None and self._is_large_object(size_ratio, area_ratio, size_th, area_th):
            return large_area_factor

        if coarse_search_parameter is not None and coarse_search_parameter.enabled and \
                _has_coarse_area_factor(coarse_search_parameter) and \
                rng_engine.random() < coarse_search_parameter.probability and \
                self._is_small_object_by_ratio(
                    size_ratio, area_ratio,
                    coarse_search_parameter.small_object_size_ratio_threshold,
                    coarse_search_parameter.small_object_area_ratio_threshold):
            return _sample_coarse_area_factor(coarse_search_parameter, rng_engine)

        return area_factor

    def _should_use_full_image_search(self, bbox: np.ndarray, image: torch.Tensor) -> bool:
        if not self.siamfc_cropping_parameter.large_object_full_image_search:
            return False

        size_ratio, area_ratio = self._get_object_ratios(bbox, image)
        if size_ratio is None or area_ratio is None:
            return False

        return self._is_large_object(
            size_ratio,
            area_ratio,
            self.siamfc_cropping_parameter.large_object_size_ratio_threshold,
            self.siamfc_cropping_parameter.large_object_area_ratio_threshold)

    def prepare(self, name: str, rng_engine: np.random.Generator, context: dict,
                coarse_search_parameter: Optional[CoarseSearchTrainingParameter] = None):
        bbox = context[f'{name}_bbox']
        image = context[f'{name}_image']

        if self._should_use_full_image_search(bbox, image):
            context[f'{name}_cropping_parameter'] = _get_full_image_cropping_params(
                image, self.siamfc_cropping_parameter.output_size)
            context[f'{name}_cropping_is_success'] = True
            context[f'{name}_effective_area_factor'] = None
            context[f'{name}_full_image_search'] = True
            return True

        effective_area_factor = self._get_effective_area_factor(
            bbox, image, rng_engine, coarse_search_parameter)

        cropping_parameter, is_success = \
            prepare_siamfc_cropping_with_augmentation(
                bbox,
                effective_area_factor,
                self.siamfc_cropping_parameter.output_size,
                self.siamfc_cropping_parameter.scale_jitter_factor,
                self.siamfc_cropping_parameter.translation_jitter_factor,
                rng_engine,
                self.siamfc_cropping_parameter.output_min_object_size_in_pixel,
                self.siamfc_cropping_parameter.output_max_object_size_in_pixel,
                self.siamfc_cropping_parameter.output_min_object_size_in_ratio,
                self.siamfc_cropping_parameter.output_max_object_size_in_ratio)

        context[f'{name}_cropping_parameter'] = cropping_parameter
        context[f'{name}_cropping_is_success'] = is_success
        context[f'{name}_effective_area_factor'] = effective_area_factor
        context[f'{name}_full_image_search'] = False
        return is_success

    def do(self, name: str, context: dict, normalized: bool = True):
        cropping_parameter = context[f'{name}_cropping_parameter']
        image = context[f'{name}_image']
        image_cropped, context[f'{name}_image_mean'], cropping_parameter = \
            apply_siamfc_cropping(image, self.siamfc_cropping_parameter.output_size, cropping_parameter,
                                  interpolation_mode=self.siamfc_cropping_parameter.interpolation_mode,
                                  align_corners=self.siamfc_cropping_parameter.interpolation_align_corners)
        if normalized:
            image_cropped.div_(255.)
        context[f'{name}_cropping_parameter'] = cropping_parameter
        context[f'{name}_cropped_image'] = image_cropped
        if context[f'{name}_cropping_is_success']:
            context[f'{name}_cropped_bbox'] = apply_siamfc_cropping_to_boxes(context[f'{name}_bbox'],
                                                                             cropping_parameter)


def _has_coarse_area_factor(coarse_search_parameter: CoarseSearchTrainingParameter) -> bool:
    return coarse_search_parameter.coarse_area_factor is not None or \
        coarse_search_parameter.coarse_area_factor_range is not None


def _sample_coarse_area_factor(coarse_search_parameter: CoarseSearchTrainingParameter,
                               rng_engine: np.random.Generator) -> float:
    if coarse_search_parameter.coarse_area_factor_range is not None:
        low, high = coarse_search_parameter.coarse_area_factor_range
        return float(rng_engine.uniform(low, high))

    return coarse_search_parameter.coarse_area_factor


def _get_full_image_cropping_params(image: torch.Tensor, output_size: np.ndarray) -> np.ndarray:
    h, w = image.shape[-2:]
    scale = np.array((float(output_size[0]) / float(w), float(output_size[1]) / float(h)), dtype=np.float64)
    translation = np.array((0., 0.), dtype=np.float64)
    return np.stack((scale, translation))


def _decode_image_with_cache(name: str, frame: SOTFrameInfo, cache: dict, context: dict):
    if frame.image in cache:
        context[f'{name}_image'] = cache[frame.image]
        return
    image = frame.image()

    image = torch.from_numpy(image)
    image = torch.permute(image, (2, 0, 1)).contiguous()
    image = image.to(torch.float32)

    cache[frame.image] = image
    context[f'{name}_image'] = image


class SiamTrackerTrainingPairProcessorBatchCollator:
    def __init__(self, dtype: torch.dtype,
                 additional_collators: Optional[Sequence[ExtraTransform_DataCollector]] = None,
                 global_local_search_enabled: bool = False):
        self.dtype = dtype
        self.additional_collators = additional_collators
        self.global_local_search_enabled = global_local_search_enabled

    def __call__(self, batch: Sequence[Mapping], collated: TrainData):
        collated.input.update({
            'z': collate_element_as_torch_tensor(batch, 'z_cropped_image').to(self.dtype),
            'x': collate_element_as_torch_tensor(batch, 'x_cropped_image').to(self.dtype),
        })
        if self.global_local_search_enabled:
            collated.input['x_global'] = collate_element_as_torch_tensor(batch, 'x_global_image').to(self.dtype)
            collated.input['x_global_valid'] = collate_element_as_torch_tensor(batch, 'x_global_valid')
        collated.miscellanies.update({'is_positive': collate_element_as_np_array(batch, 'is_positive')})

        if self.additional_collators is not None:
            for additional_collator in self.additional_collators:
                additional_collator(batch, collated)


class SiamTrackerTrainingPairProcessorMainProcessLoggingHook(MainProcessDataPipeline):
    def pre_process(self, input_data: TrainData) -> TrainData:
        is_positive = input_data.miscellanies['is_positive']
        positive_sample_ratio = (np.sum(is_positive) / len(is_positive)).item()
        get_current_metric_logger().log({'positive_pair': positive_sample_ratio})
        return input_data

from typing import Tuple
import numpy as np
import torch
from timm.layers import to_2tuple

from trackit.core.runtime.build_context import BuildContext
from trackit.miscellanies.printing import pretty_format
from .plugin.builder import build_plugins
from .augmentation.builder import build_augmentation_pipeline
from .processor import SiamTrackerTrainingPairProcessor, SiamTrackerTrainingPairProcessorBatchCollator, \
    SiamTrackerTrainingPairProcessorMainProcessLoggingHook, SiamFCCroppingParameter, GlobalLocalSearchParameter, \
    CoarseSearchTrainingParameter


def _build_siamfc_cropping_parameter(siamfc_cropping_config: dict, output_size: Tuple[int, int],
                                     interpolation_mode: str,
                                     interpolation_align_corners: bool) -> SiamFCCroppingParameter:
    area_factor = siamfc_cropping_config['area_factor']
    scale_jitter_factor = siamfc_cropping_config.get('scale_jitter', 0.)
    translation_jitter_factor = siamfc_cropping_config.get('translation_jitter', 0.)
    output_min_object_size_in_pixel = np.array(to_2tuple(siamfc_cropping_config.get('min_object_size', (0., 0.))))
    output_max_object_size_in_pixel = np.array(
        to_2tuple(siamfc_cropping_config.get('max_object_size', (float("inf"), float("inf")))))
    output_min_object_size_in_ratio = siamfc_cropping_config.get('min_object_ratio', 0.)
    output_max_object_size_in_ratio = siamfc_cropping_config.get('max_object_ratio', 1.)

    large_object_size_ratio_threshold = siamfc_cropping_config.get('large_object_size_ratio_threshold')
    large_object_area_ratio_threshold = siamfc_cropping_config.get('large_object_area_ratio_threshold')
    large_object_area_factor = siamfc_cropping_config.get('large_object_area_factor')

    return SiamFCCroppingParameter(
        np.array(output_size),
        area_factor,
        scale_jitter_factor,
        translation_jitter_factor,
        output_min_object_size_in_pixel,
        output_min_object_size_in_ratio,
        output_max_object_size_in_pixel,
        output_max_object_size_in_ratio,
        interpolation_mode,
        interpolation_align_corners,
        large_object_size_ratio_threshold,
        large_object_area_ratio_threshold,
        large_object_area_factor,
    )


def _build_global_local_search_parameter(search_region_config: dict) -> GlobalLocalSearchParameter:
    global_local_config = search_region_config.get('global_local', {})
    return GlobalLocalSearchParameter(
        global_local_config.get('enabled', False),
        global_local_config.get('small_object_size_ratio_threshold'),
        global_local_config.get('small_object_area_ratio_threshold'),
    )


def _build_coarse_search_training_parameter(search_region_config: dict) -> CoarseSearchTrainingParameter:
    coarse_search_config = search_region_config.get('coarse_search', {})
    return CoarseSearchTrainingParameter(
        coarse_search_config.get('enabled', False),
        coarse_search_config.get('probability', 0.),
        coarse_search_config.get('small_object_size_ratio_threshold'),
        coarse_search_config.get('small_object_area_ratio_threshold'),
        coarse_search_config.get('large_object_enabled', False),
        coarse_search_config.get('large_object_size_ratio_threshold'),
        coarse_search_config.get('large_object_area_ratio_threshold'),
        coarse_search_config.get('coarse_area_factor'),
    )


def build_siamese_tracker_training_data_processing_components(transform_config: dict, config: dict,
                                                              build_context: BuildContext, dtype: torch.dtype):
    additional_processors, additional_data_collators, additional_data_pipelines_on_main_process = (
        build_plugins(transform_config, config, build_context, dtype))

    common_config = config['common']
    interpolation_mode = common_config['interpolation_mode']
    interpolation_align_corners = common_config['interpolation_align_corners']

    template_siamfc_cropping_parameter = \
        _build_siamfc_cropping_parameter(transform_config['SiamFC_cropping']['template'],
                                         common_config['template_size'],
                                         interpolation_mode, interpolation_align_corners)

    search_region_config = transform_config['SiamFC_cropping']['search_region']
    search_region_siamfc_cropping_parameter = \
        _build_siamfc_cropping_parameter(search_region_config,
                                         common_config['search_region_size'],
                                         interpolation_mode, interpolation_align_corners)
    global_local_search_parameter = _build_global_local_search_parameter(search_region_config)
    coarse_search_training_parameter = _build_coarse_search_training_parameter(search_region_config)

    augmentation_pipeline = build_augmentation_pipeline(transform_config['augmentation'])
    if 'static_image_augmentation' in transform_config:
        static_image_augmentation_pipeline = build_augmentation_pipeline(transform_config['static_image_augmentation'])
    else:
        static_image_augmentation_pipeline = augmentation_pipeline
    processor = SiamTrackerTrainingPairProcessor(
        template_siamfc_cropping_parameter,
        search_region_siamfc_cropping_parameter,
        augmentation_pipeline, static_image_augmentation_pipeline,
        common_config['normalization'],
        global_local_search_parameter,
        coarse_search_training_parameter,
        additional_processors,
        transform_config.get('visualize', False))

    batch_collator = SiamTrackerTrainingPairProcessorBatchCollator(
        dtype, additional_data_collators, global_local_search_parameter.enabled)
    print('transform config:\n' + pretty_format(transform_config, indent_level=1))
    return processor, batch_collator, (
        SiamTrackerTrainingPairProcessorMainProcessLoggingHook(), *additional_data_pipelines_on_main_process)

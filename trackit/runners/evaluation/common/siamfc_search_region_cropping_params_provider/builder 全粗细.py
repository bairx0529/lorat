from timm.layers import to_2tuple

from trackit.miscellanies.printing import pretty_format
from . import CroppingParameterProviderFactory


def build_siamfc_search_region_cropping_parameter_provider_factory(siamfc_search_region_cropping_config: dict):
    tracking_curation_process_method = siamfc_search_region_cropping_config['type']
    if tracking_curation_process_method == 'simple':
        from .simple import SiamFCCroppingParameterSimpleProvider

        min_object_size = siamfc_search_region_cropping_config.get('min_object_size', 1.)
        min_object_size = to_2tuple(min_object_size)
        area_factor = siamfc_search_region_cropping_config['area_factor']

        large_object_size_ratio_threshold = siamfc_search_region_cropping_config.get(
            'large_object_size_ratio_threshold')
        large_object_area_ratio_threshold = siamfc_search_region_cropping_config.get(
            'large_object_area_ratio_threshold')
        large_object_exit_size_ratio_threshold = siamfc_search_region_cropping_config.get(
            'large_object_exit_size_ratio_threshold')
        large_object_exit_area_ratio_threshold = siamfc_search_region_cropping_config.get(
            'large_object_exit_area_ratio_threshold')
        large_object_area_factor = siamfc_search_region_cropping_config.get('large_object_area_factor')
        global_local_config = siamfc_search_region_cropping_config.get('global_local', {})
        coarse_to_fine_config = siamfc_search_region_cropping_config.get('coarse_to_fine', {})

        curation_parameter_provider = SiamFCCroppingParameterSimpleProvider(
            area_factor,
            min_object_size,
            large_object_size_ratio_threshold,
            large_object_area_ratio_threshold,
            large_object_exit_size_ratio_threshold,
            large_object_exit_area_ratio_threshold,
            large_object_area_factor,
            global_local_config.get('enabled', False),
            global_local_config.get('small_object_size_ratio_threshold'),
            global_local_config.get('small_object_area_ratio_threshold'),
            coarse_to_fine_config.get('enabled', False),
            coarse_to_fine_config.get('small_object_size_ratio_threshold'),
            coarse_to_fine_config.get('small_object_area_ratio_threshold'),
            coarse_to_fine_config.get('large_object_enabled', False),
            coarse_to_fine_config.get('large_object_size_ratio_threshold'),
            coarse_to_fine_config.get('large_object_area_ratio_threshold'),
            coarse_to_fine_config.get('coarse_area_factor'),
            coarse_to_fine_config.get('trigger_score_threshold'),
            coarse_to_fine_config.get('replace_score_margin', 0.),
        )
        print("Using simple SiamFC cropping strategy\n" + pretty_format(
            siamfc_search_region_cropping_config, indent_level=1))
    else:
        raise NotImplementedError("Unknown curation parameter provider type: {}".format(
            tracking_curation_process_method))
    return CroppingParameterProviderFactory(curation_parameter_provider)

from typing import Dict, Tuple, Callable, Any, Optional, List, Sequence
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary_
from trackit.core.utils.siamfc_cropping import apply_siamfc_cropping, apply_siamfc_cropping_to_boxes, \
    reverse_siamfc_cropping_params, apply_siamfc_cropping_subpixel, scale_siamfc_cropping_params
from trackit.core.transforms.dataset_norm_stats import get_dataset_norm_stats_transform
from trackit.data.protocol.eval_input import TrackerEvalData
from trackit.miscellanies.image.pil_interop import to_pil_image
from trackit.runners.evaluation.common.siamfc_search_region_cropping_params_provider import CroppingParameterProvider
from ...types import TrackerEvaluationPipeline_Context, TrackingPipeline_ResultHolder
from .... import EvaluatorContext
from ....components.post_process import TrackerOutputPostProcess
from ....components.segmentation import Segmentify_PostProcessor
from ....components.tensor_cache import CacheService, TensorCache

from .plugins import TrackingPipelinePlugin
from .. import TrackingPipeline


@dataclass
class _LocalContext:
    total_frames: int
    reset_frame_indices: List[int] = field(default_factory=list)
    siamfc_cropping_params_provider: Optional[CroppingParameterProvider] = None
    mask_palette = None


class OneStreamTrackerPipeline(TrackingPipeline):
    def __init__(self, device: torch.device,
                 template_image_size: Tuple[int, int],
                 search_region_image_size: Tuple[int, int],  # W, H
                 search_curation_parameter_provider_factory: Callable[[], CroppingParameterProvider],
                 model_output_post_process: TrackerOutputPostProcess,
                 segmentify_post_process: Optional[Segmentify_PostProcessor],
                 interpolation_mode: str, interpolation_align_corners: bool,
                 norm_stats_dataset_name: str, visualization: bool,
                 plugins: Sequence[TrackingPipelinePlugin]):
        self.template_image_size = template_image_size
        self.search_region_image_size = search_region_image_size

        self.search_image_cropping_params_provider_factory = search_curation_parameter_provider_factory
        self.interpolation_mode = interpolation_mode
        self.interpolation_align_corners = interpolation_align_corners

        self.model_output_post_process = model_output_post_process
        self.segmentify_post_process = segmentify_post_process
        self.device = device

        self.image_normalization_transform_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)
        self.visualization = visualization

        self.plugins = plugins

    def start(self, context: EvaluatorContext, global_objects: dict):
        max_num_concurrent = context.max_batch_size * context.num_input_data_streams
        max_batch_size = context.max_batch_size

        template_shape = (3, self.template_image_size[1], self.template_image_size[0])
        search_region_shape = (3, self.search_region_image_size[1], self.search_region_image_size[0])

        self.dtype = context.dtype
        self.all_tracking_task_local_contexts: Dict[Any, _LocalContext] = {}
        self.all_tracking_template_cache = CacheService(TensorCache(max_num_concurrent, template_shape,
                                                                    self.device, self.dtype))
        self.all_tracking_template_image_mean_cache = CacheService(TensorCache(max_num_concurrent, (3,), self.device))
        global_objects['template_cache'] = self.all_tracking_template_cache
        global_objects['template_image_mean_cache'] = self.all_tracking_template_image_mean_cache

        self.cropping_parameter_cache = np.full((max_batch_size, 2, 2), float('nan'), dtype=np.float64)
        self.search_region_cache = torch.full((max_batch_size, *search_region_shape), float('nan'),
                                              dtype=torch.float, device=self.device)
        self.model_output_post_process.start()
        if self.segmentify_post_process is not None:
            self.segmentify_post_process.start(max_batch_size)

        for plugin in self.plugins:
            plugin.start(context, global_objects)

    def stop(self, context: EvaluatorContext, global_objects: dict):
        for plugin in self.plugins:
            plugin.stop(context, global_objects)

        if self.segmentify_post_process is not None:
            self.segmentify_post_process.stop()
        self.model_output_post_process.stop()
        assert len(self.all_tracking_task_local_contexts) == 0, "bug check: some tracking sequences are not finished"
        del self.cropping_parameter_cache
        del self.search_region_cache
        del self.all_tracking_template_cache
        del self.all_tracking_template_image_mean_cache
        del self.all_tracking_task_local_contexts
        del self.dtype

    def initialize(self, data: TrackerEvalData, model, context: TrackerEvaluationPipeline_Context, raw_model: nn.Module):
        for task in data.tasks:
            if task.task_creation_context is not None:
                assert task.id not in self.all_tracking_task_local_contexts
                self.all_tracking_task_local_contexts[task.id] = _LocalContext(task.task_creation_context.length)

        for task in data.tasks:
            if task.tracker_do_init_context is not None:
                init_context = task.tracker_do_init_context
                self.all_tracking_template_cache.put(task.id, init_context.input_data['curated_image'])
                self.all_tracking_template_image_mean_cache.put(task.id, init_context.input_data['image_mean'])
                cropping_params_provider = self.search_image_cropping_params_provider_factory()
                cropping_params_provider.initialize(init_context.gt_bbox)
                task_context = self.all_tracking_task_local_contexts[task.id]
                task_context.siamfc_cropping_params_provider = cropping_params_provider
                task_context.reset_frame_indices.append(init_context.frame_index)
                if init_context.gt_mask is not None:
                    task_context.mask_palette = init_context.gt_mask.getpalette()

        model_input_params = {}
        for plugin in self.plugins:
            plugin.prepare_initialization(data, model_input_params, context)

        model_initialization_output = model(model_input_params) if len(model_input_params) > 0 else None

        for plugin in self.plugins:
            plugin.on_initialized(data, model_initialization_output, context)

    def track(self, data: TrackerEvalData, model, context: TrackerEvaluationPipeline_Context,
              result: TrackingPipeline_ResultHolder, raw_model: nn.Module):
        num_tracking_sequence = 0
        task_ids = []
        x_image_size_list = []
        x_frame_indices = []
        x_images = []
        x_image_means = []
        x_cropping_params_providers = []
        coarse_to_fine_flags = []
        for task in data.tasks:
            if task.tracker_do_tracking_context is not None:
                track_context = task.tracker_do_tracking_context
                template_image_mean = self.all_tracking_template_image_mean_cache.get(task.id)
                cropping_params_provider = self.all_tracking_task_local_contexts[
                    task.id].siamfc_cropping_params_provider

                image = track_context.input_data['image'].to(torch.float32)
                H, W = image.shape[-2:]
                image_size = np.array((W, H), dtype=np.int32)

                use_coarse_to_fine = False
                if hasattr(cropping_params_provider, 'should_use_coarse_to_fine'):
                    use_coarse_to_fine = cropping_params_provider.should_use_coarse_to_fine(image_size)

                cropping_params = cropping_params_provider.get(
                    np.array(self.search_region_image_size),
                    image_size=image_size
                )

                x_image_size_list.append(image_size)
                x_images.append(image)
                x_image_means.append(template_image_mean)
                x_cropping_params_providers.append(cropping_params_provider)
                coarse_to_fine_flags.append(use_coarse_to_fine)
                _, _, cropping_params = \
                    apply_siamfc_cropping(image, np.array(self.search_region_image_size), cropping_params,
                                          self.interpolation_mode, self.interpolation_align_corners,
                                          template_image_mean,
                                          out_image=self.search_region_cache[num_tracking_sequence, ...])
                self.cropping_parameter_cache[num_tracking_sequence, ...] = cropping_params
                num_tracking_sequence += 1
                task_ids.append(task.id)
                x_frame_indices.append(track_context.frame_index)

        model_outputs = None
        if num_tracking_sequence > 0:
            x_cropping_params = self.cropping_parameter_cache[: num_tracking_sequence, ...].copy()
            context.temporary_objects['task_ids'] = task_ids
            context.temporary_objects['x_frame_sizes'] = x_image_size_list
            context.temporary_objects['x_frame_indices'] = x_frame_indices
            context.temporary_objects['x_cropping_params'] = x_cropping_params

            z = self.all_tracking_template_cache.get_batch(task_ids)
            x = self.search_region_cache[: num_tracking_sequence, ...]
            x = x / 255.
            self.image_normalization_transform_(x)
            x = x.to(self.dtype)

            model_input_params = {'z': z, 'x': x}
            for plugin in self.plugins:
                plugin.prepare_tracking(data, model_input_params, context)

            model_outputs = model(model_input_params) if len(model_input_params) > 0 else None

            if model_outputs is not None:
                outputs = self.model_output_post_process(model_outputs)
                all_predicted_score = outputs['confidence']
                all_predicted_bounding_box = outputs['box']
                all_predicted_mask = outputs.get('mask', None)

                assert all_predicted_score.ndim == 1
                assert all_predicted_bounding_box.ndim == 2
                assert all_predicted_bounding_box.shape[1] == 4
                assert len(task_ids) == len(all_predicted_score) == len(all_predicted_bounding_box)
                if all_predicted_mask is not None:
                    assert all_predicted_mask.ndim == 3
                    assert all_predicted_mask.shape[0] == len(task_ids)

                all_predicted_score_cpu = all_predicted_score.cpu()
                assert torch.all(torch.isfinite(all_predicted_score_cpu))
                all_predicted_bounding_box_cpu = all_predicted_bounding_box.cpu()
                assert torch.all(torch.isfinite(all_predicted_bounding_box_cpu))

                all_predicted_score = all_predicted_score_cpu.numpy()
                all_predicted_bounding_box = all_predicted_bounding_box_cpu.to(torch.float64).numpy()

                all_predicted_bounding_box_on_full_search_image = apply_siamfc_cropping_to_boxes(
                    all_predicted_bounding_box, reverse_siamfc_cropping_params(x_cropping_params))
                for predicted_bounding_box_on_full_search_image, image_size in zip(
                        all_predicted_bounding_box_on_full_search_image, x_image_size_list):
                    bbox_clip_to_image_boundary_(predicted_bounding_box_on_full_search_image, image_size)

                coarse_to_fine_indices = []
                for index, use_coarse_to_fine in enumerate(coarse_to_fine_flags):
                    if not use_coarse_to_fine:
                        continue
                    trigger_score_threshold = None
                    provider = x_cropping_params_providers[index]
                    if hasattr(provider, 'get_coarse_to_fine_trigger_score_threshold'):
                        trigger_score_threshold = provider.get_coarse_to_fine_trigger_score_threshold()
                    if trigger_score_threshold is None or all_predicted_score[index] < trigger_score_threshold:
                        coarse_to_fine_indices.append(index)

                if len(coarse_to_fine_indices) > 0:
                    coarse_cropping_params = np.full((len(coarse_to_fine_indices), 2, 2), float('nan'), dtype=np.float64)
                    for coarse_index, original_index in enumerate(coarse_to_fine_indices):
                        provider = x_cropping_params_providers[original_index]
                        coarse_area_factor = provider.get_coarse_to_fine_area_factor() \
                            if hasattr(provider, 'get_coarse_to_fine_area_factor') else None
                        coarse_params = provider.get(
                            np.array(self.search_region_image_size),
                            image_size=x_image_size_list[original_index],
                            area_factor=coarse_area_factor)
                        _, _, coarse_params = apply_siamfc_cropping(
                            x_images[original_index], np.array(self.search_region_image_size), coarse_params,
                            self.interpolation_mode, self.interpolation_align_corners,
                            x_image_means[original_index],
                            out_image=self.search_region_cache[coarse_index, ...])
                        coarse_cropping_params[coarse_index, ...] = coarse_params

                    coarse_x = self.search_region_cache[: len(coarse_to_fine_indices), ...]
                    coarse_x = coarse_x / 255.
                    self.image_normalization_transform_(coarse_x)
                    coarse_x = coarse_x.to(self.dtype)
                    coarse_indices_tensor = torch.as_tensor(coarse_to_fine_indices, dtype=torch.long, device=z.device)
                    coarse_model_input_params = {
                        'z': z.index_select(0, coarse_indices_tensor),
                        'x': coarse_x,
                    }
                    if 'z_feat_mask' in model_input_params:
                        coarse_model_input_params['z_feat_mask'] = model_input_params['z_feat_mask'].index_select(
                            0, coarse_indices_tensor)

                    coarse_model_outputs = model(coarse_model_input_params)
                    coarse_outputs = self.model_output_post_process(coarse_model_outputs)
                    coarse_predicted_bounding_box = coarse_outputs['box'].cpu()
                    assert torch.all(torch.isfinite(coarse_predicted_bounding_box))
                    coarse_predicted_bounding_box = coarse_predicted_bounding_box.to(torch.float64).numpy()
                    coarse_predicted_bounding_box_on_full_search_image = apply_siamfc_cropping_to_boxes(
                        coarse_predicted_bounding_box, reverse_siamfc_cropping_params(coarse_cropping_params))

                    fine_cropping_params = np.full((len(coarse_to_fine_indices), 2, 2), float('nan'), dtype=np.float64)
                    for fine_index, original_index in enumerate(coarse_to_fine_indices):
                        bbox_clip_to_image_boundary_(coarse_predicted_bounding_box_on_full_search_image[fine_index],
                                                     x_image_size_list[original_index])
                        fine_params = x_cropping_params_providers[original_index].get_for_bbox(
                            coarse_predicted_bounding_box_on_full_search_image[fine_index],
                            np.array(self.search_region_image_size),
                            image_size=x_image_size_list[original_index])
                        _, _, fine_params = apply_siamfc_cropping(
                            x_images[original_index], np.array(self.search_region_image_size), fine_params,
                            self.interpolation_mode, self.interpolation_align_corners,
                            x_image_means[original_index],
                            out_image=self.search_region_cache[fine_index, ...])
                        fine_cropping_params[fine_index, ...] = fine_params

                    fine_x = self.search_region_cache[: len(coarse_to_fine_indices), ...]
                    fine_x = fine_x / 255.
                    self.image_normalization_transform_(fine_x)
                    fine_x = fine_x.to(self.dtype)
                    fine_model_input_params = {
                        'z': z.index_select(0, coarse_indices_tensor),
                        'x': fine_x,
                    }
                    if 'z_feat_mask' in model_input_params:
                        fine_model_input_params['z_feat_mask'] = model_input_params['z_feat_mask'].index_select(
                            0, coarse_indices_tensor)

                    fine_model_outputs = model(fine_model_input_params)
                    fine_outputs = self.model_output_post_process(fine_model_outputs)
                    fine_predicted_score = fine_outputs['confidence'].cpu()
                    fine_predicted_bounding_box = fine_outputs['box'].cpu()
                    assert torch.all(torch.isfinite(fine_predicted_score))
                    assert torch.all(torch.isfinite(fine_predicted_bounding_box))

                    fine_predicted_score = fine_predicted_score.numpy()
                    fine_predicted_bounding_box = fine_predicted_bounding_box.to(torch.float64).numpy()
                    fine_predicted_bounding_box_on_full_search_image = apply_siamfc_cropping_to_boxes(
                        fine_predicted_bounding_box, reverse_siamfc_cropping_params(fine_cropping_params))

                    for fine_index, original_index in enumerate(coarse_to_fine_indices):
                        provider = x_cropping_params_providers[original_index]
                        replace_score_margin = provider.get_coarse_to_fine_replace_score_margin() \
                            if hasattr(provider, 'get_coarse_to_fine_replace_score_margin') else 0.
                        if fine_predicted_score[fine_index] <= all_predicted_score[original_index] + replace_score_margin:
                            continue

                        bbox_clip_to_image_boundary_(fine_predicted_bounding_box_on_full_search_image[fine_index],
                                                     x_image_size_list[original_index])
                        all_predicted_score[original_index] = fine_predicted_score[fine_index]
                        all_predicted_bounding_box[original_index] = fine_predicted_bounding_box[fine_index]
                        all_predicted_bounding_box_on_full_search_image[original_index] = \
                            fine_predicted_bounding_box_on_full_search_image[fine_index]
                        x_cropping_params[original_index] = fine_cropping_params[fine_index]

                all_predicted_mask_on_full_search_image = None
                if all_predicted_mask is not None:
                    all_predicted_mask_on_full_search_image = []
                    for curr_mask, curr_image_size, curr_cropping_parameter in zip(
                            all_predicted_mask, x_image_size_list, x_cropping_params):
                        mask_h, mask_w = curr_mask.shape
                        curr_cropping_parameter = scale_siamfc_cropping_params(
                            curr_cropping_parameter,
                            np.array(self.search_region_image_size),
                            np.array((mask_w, mask_h))
                        )
                        predicted_mask_on_full_search_image = apply_siamfc_cropping_subpixel(
                            curr_mask.to(torch.float32).unsqueeze(0),
                            np.array(curr_image_size), reverse_siamfc_cropping_params(curr_cropping_parameter),
                            self.interpolation_mode, self.interpolation_align_corners)
                        all_predicted_mask_on_full_search_image.append(
                            predicted_mask_on_full_search_image.squeeze(0).to(torch.bool).cpu().numpy())
                else:
                    if self.segmentify_post_process is not None:
                        full_search_region_images = []

                        for task in data.tasks:
                            if task.tracker_do_tracking_context is not None:
                                full_search_region_images.append(task.tracker_do_tracking_context.input_data['image'])
                        all_predicted_mask_on_full_search_image = (
                            self.segmentify_post_process(full_search_region_images,
                                                         all_predicted_bounding_box_on_full_search_image))

                for index, (task_id, image_size, frame_index) in enumerate(
                        zip(task_ids, x_image_size_list, x_frame_indices)):
                    predicted_score = all_predicted_score[index].item()
                    predicted_bounding_box_on_full_search_image = all_predicted_bounding_box_on_full_search_image[index]
                    local_task_context = self.all_tracking_task_local_contexts[task_id]
                    local_task_context.siamfc_cropping_params_provider.update(
                        predicted_score,
                        predicted_bounding_box_on_full_search_image,
                        image_size
                    )
                    predicted_mask_on_full_search_image = all_predicted_mask_on_full_search_image[index] \
                        if all_predicted_mask_on_full_search_image is not None else None
                    if predicted_mask_on_full_search_image is not None:
                        predicted_mask_on_full_search_image = to_pil_image(
                            predicted_mask_on_full_search_image,
                            local_task_context.mask_palette
                        )
                    result.submit(task_id,
                                  predicted_bounding_box_on_full_search_image,
                                  predicted_score,
                                  predicted_mask_on_full_search_image)
                    if self.visualization:
                        from .visualization import visualize_tracking_result
                        sequence_info = context.history[task_id].sequence_info
                        x = self.search_region_cache[index, ...]
                        predicted_bounding_box = all_predicted_bounding_box[index]
                        predicted_mask = all_predicted_mask[index] if all_predicted_mask is not None else None
                        visualize_tracking_result(sequence_info.dataset_name, sequence_info.sequence_name, frame_index,
                                                  x, predicted_bounding_box,
                                                  predicted_mask, predicted_mask_on_full_search_image)

                assert result.is_all_submitted()

        for plugin in self.plugins:
            plugin.on_tracked(data, model_outputs, context, result)

        for task in data.tasks:
            if task.do_task_finalization:
                self.all_tracking_template_cache.delete(task.id)
                self.all_tracking_template_image_mean_cache.delete(task.id)
                self.all_tracking_task_local_contexts.pop(task.id)

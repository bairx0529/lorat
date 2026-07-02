import numpy as np
import torch
from dataclasses import dataclass, field

from trackit.core.operator.numpy.bbox.utility.image import bbox_clip_to_image_boundary_
from trackit.core.operator.numpy.bbox.validity import bbox_is_valid
from trackit.core.utils.siamfc_cropping import prepare_siamfc_cropping_with_augmentation, apply_siamfc_cropping, \
    apply_siamfc_cropping_to_boxes
from typing import Optional, Sequence, Mapping, Tuple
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
    output_max_object_size_in_pixel: np.ndarray = field(default_factory=lambda: np.array((float("inf"), float("inf"))))
    output_max_object_size_in_ratio: float = 1.
    interpolation_mode: str = 'bilinear'
    interpolation_align_corners: bool = False


class SiamTrackerTrainingPairProcessor(SiameseTrackerTrain_DataTransform):
    def __init__(self,
                 template_siamfc_cropping_parameter: SiamFCCroppingParameter,
                 search_region_siamfc_cropping_parameter: SiamFCCroppingParameter,
                 augmentation_pipeline: AugmentationPipeline,
                 static_image_augmentation_pipeline: AugmentationPipeline,
                 norm_stats_dataset_name: str,
                 additional_processors: Optional[Sequence[ExtraTransform]] = None,
                 visualize: bool = False,
                 # 兼容旧配置：不使用概率
                 full_image_resize_prob: float = 0.7,
                 # 兼容旧配置：不再用比例阈值
                 min_target_ratio: float = 0.08,
                 # ✅ 新增：来自 config.common.search_region_feat_size，例如 [16,16] / [27,27]
                 search_region_feat_size: Optional[Sequence[int]] = None,
                 # ✅ 新增：阈值系数，阈值 = k * eff_stride（建议 2~3）
                 min_target_feat_k: float = 2.5):
        self.template_siamfc_cropping = SiamFCCropping(template_siamfc_cropping_parameter)
        self.search_region_siamfc_cropping = SiamFCCropping(search_region_siamfc_cropping_parameter)

        self.augmentation_pipeline = augmentation_pipeline
        self.static_image_augmentation_pipeline = static_image_augmentation_pipeline
        self.additional_processors = additional_processors

        self.image_normalize_transform_ = get_dataset_norm_stats_transform(norm_stats_dataset_name, inplace=True)
        self.norm_stats_dataset_name = norm_stats_dataset_name
        self.visualize = visualize

        # 仅为兼容旧字段（不参与判定）
        self.min_target_ratio = float(min_target_ratio)

        # ✅ 自适应阈值所需信息
        self.search_region_feat_size = None if search_region_feat_size is None else tuple(search_region_feat_size)
        self.min_target_feat_k = float(min_target_feat_k)

    def __call__(self, training_pair: SiameseTrainingPair, rng_engine: np.random.Generator):
        context = {
            'is_positive': training_pair.is_positive,
            'z_bbox': training_pair.template.object_bbox,
            'x_bbox': training_pair.search.object_bbox
        }

        # template：SiamFC crop
        assert self.template_siamfc_cropping.prepare('z', rng_engine, context)

        is_positive = training_pair.is_positive

        image_decoding_cache = {}
        _decode_image_with_cache('z', training_pair.template, image_decoding_cache, context)
        _decode_image_with_cache('x', training_pair.search, image_decoding_cache, context)
        is_same_image = len(image_decoding_cache) == 1
        del image_decoding_cache

        # template crop
        self.template_siamfc_cropping.do('z', context)

        # search：GT gate（小目标 → SiamFC crop；否则 → 整图缩放）
        x_image = context['x_image']
        x_bbox = context['x_bbox']

        target_size = self.search_region_siamfc_cropping.siamfc_cropping_parameter.output_size
        interpolation_mode = self.search_region_siamfc_cropping.siamfc_cropping_parameter.interpolation_mode
        align_corners = self.search_region_siamfc_cropping.siamfc_cropping_parameter.interpolation_align_corners

        # 1) 估计整图缩放后的 GT 目标尺度（仍然是 GT 驱动）
        H, W = x_image.shape[-2], x_image.shape[-1]
        target_h, target_w = float(target_size[0]), float(target_size[1])
        scale_fit = min(target_h / float(H), target_w / float(W))

        gt_w = float(x_bbox[2] - x_bbox[0])
        gt_h = float(x_bbox[3] - x_bbox[1])
        min_side_after = min(gt_w, gt_h) * scale_fit

        # 2) ✅ 自适应阈值：用“特征格覆盖像素”来定义最小可见目标
        # eff_stride = min(target_h / feat_h, target_w / feat_w)
        eff_stride = self._get_effective_stride(target_h, target_w)
        min_target_side = self.min_target_feat_k * eff_stride

        force_siamfc = (min_side_after < min_target_side)

        if force_siamfc:
            if not self.search_region_siamfc_cropping.prepare('x', rng_engine, context):
                return None
            self.search_region_siamfc_cropping.do('x', context)
            # 统计：本样本未使用整图缩放
            context['x_used_full_image_resize'] = False
        else:
            original_size = (x_image.shape[-2], x_image.shape[-1])

            x_image_resized = _simple_resize(x_image, target_size, interpolation_mode, align_corners)
            x_image_resized.div_(255.)

            x_bbox_resized = _resize_bbox(x_bbox.copy(), original_size, target_size)

            context['x_cropped_image'] = x_image_resized
            context['x_cropped_bbox'] = x_bbox_resized
            context['x_cropping_is_success'] = True
            # 统计：本样本使用了整图缩放
            context['x_used_full_image_resize'] = True

        assert 'x_cropped_image' in context and 'x_cropped_bbox' in context

        self._do_augmentation(context, rng_engine, is_same_image)

        _bbox_clip_to_image_boundary_(context['z_cropped_bbox'], context['z_cropped_image'])
        _bbox_clip_to_image_boundary_(context['x_cropped_bbox'], context['x_cropped_image'])

        self.image_normalize_transform_(context['z_cropped_image'])
        self.image_normalize_transform_(context['x_cropped_image'])

        data = {}
        if self.additional_processors is not None:
            for processor in self.additional_processors:
                processor(training_pair, context, data, rng_engine)

        data['z_cropped_image'] = context['z_cropped_image']
        data['x_cropped_image'] = context['x_cropped_image']
        data['is_positive'] = is_positive
        # 统计字段：供 collator / logger 计算整图缩放使用比例
        data['x_used_full_image_resize'] = bool(context.get('x_used_full_image_resize', False))

        if self.visualize:
            from trackit.data.context.worker import get_current_worker_info
            from .visualization import visualize_siam_tracker_training_pair_processor
            output_path = get_current_worker_info().get_output_path()
            if output_path is not None:
                visualize_siam_tracker_training_pair_processor(output_path, training_pair, context,
                                                               self.norm_stats_dataset_name)
        return data

    def _get_effective_stride(self, target_h: float, target_w: float) -> float:
        """
        兼容不同输入尺寸/不同 feat size：
        - 有 search_region_feat_size：stride = min(target_h/feat_h, target_w/feat_w)
        - 没有则回退：假设 feat=16（224默认）→ stride≈target/16
        """
        if self.search_region_feat_size is not None and len(self.search_region_feat_size) >= 2:
            fh, fw = float(self.search_region_feat_size[0]), float(self.search_region_feat_size[1])
            if fh > 0 and fw > 0:
                return min(target_h / fh, target_w / fw)

        # fallback（保证能跑）：默认按 16×16 response map
        return min(target_h / 16.0, target_w / 16.0)

    def _do_augmentation(self, context: dict, rng_engine: np.random.Generator, is_same_image: bool):
        from .augmentation import AnnotatedImage
        augmentation_context = {
            'template': [AnnotatedImage(context['z_cropped_image'], context['z_cropped_bbox'])],
            'search_region': [AnnotatedImage(context['x_cropped_image'], context['x_cropped_bbox'])]
        }

        if is_same_image:
            self.static_image_augmentation_pipeline(augmentation_context, rng_engine)
        else:
            self.augmentation_pipeline(augmentation_context, rng_engine)

        context['z_cropped_image'] = augmentation_context['template'][0].image
        context['z_cropped_bbox'] = augmentation_context['template'][0].bbox
        context['x_cropped_image'] = augmentation_context['search_region'][0].image
        context['x_cropped_bbox'] = augmentation_context['search_region'][0].bbox


def _bbox_clip_to_image_boundary_(bbox: np.ndarray, image: torch.Tensor):
    h, w = image.shape[-2:]
    bbox_clip_to_image_boundary_(bbox, np.array((w, h)))
    assert bbox_is_valid(bbox), f'bbox:\n{bbox}\nimage_size:\n{image.shape}'


class SiamFCCropping:
    def __init__(self, siamfc_cropping_parameter: SiamFCCroppingParameter):
        self.siamfc_cropping_parameter = siamfc_cropping_parameter

    def prepare(self, name: str, rng_engine: np.random.Generator, context: dict):
        cropping_parameter, is_success = prepare_siamfc_cropping_with_augmentation(
            context[f'{name}_bbox'],
            self.siamfc_cropping_parameter.area_factor,
            self.siamfc_cropping_parameter.output_size,
            self.siamfc_cropping_parameter.scale_jitter_factor,
            self.siamfc_cropping_parameter.translation_jitter_factor,
            rng_engine,
            self.siamfc_cropping_parameter.output_min_object_size_in_pixel,
            self.siamfc_cropping_parameter.output_max_object_size_in_pixel,
            self.siamfc_cropping_parameter.output_min_object_size_in_ratio,
            self.siamfc_cropping_parameter.output_max_object_size_in_ratio
        )
        context[f'{name}_cropping_parameter'] = cropping_parameter
        context[f'{name}_cropping_is_success'] = is_success
        return is_success

    def do(self, name: str, context: dict, normalized: bool = True):
        cropping_parameter = context[f'{name}_cropping_parameter']
        image = context[f'{name}_image']
        image_cropped, context[f'{name}_image_mean'], cropping_parameter = apply_siamfc_cropping(
            image, self.siamfc_cropping_parameter.output_size, cropping_parameter,
            interpolation_mode=self.siamfc_cropping_parameter.interpolation_mode,
            align_corners=self.siamfc_cropping_parameter.interpolation_align_corners
        )
        if normalized:
            image_cropped.div_(255.)
        context[f'{name}_cropping_parameter'] = cropping_parameter
        context[f'{name}_cropped_image'] = image_cropped
        if context[f'{name}_cropping_is_success']:
            context[f'{name}_cropped_bbox'] = apply_siamfc_cropping_to_boxes(context[f'{name}_bbox'], cropping_parameter)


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


def _simple_resize(image: torch.Tensor, target_size: np.ndarray, interpolation_mode: str = 'bilinear',
                   align_corners: bool = False) -> torch.Tensor:
    """
    等比例缩放 + padding（padding 用原图 per-channel 均值）
    """
    C, H, W = image.shape
    target_h, target_w = int(target_size[0]), int(target_size[1])

    scale = min(target_h / H, target_w / W)
    new_h, new_w = int(H * scale), int(W * scale)

    import torch.nn.functional as F
    image_resized = F.interpolate(
        image.unsqueeze(0),
        size=(new_h, new_w),
        mode=interpolation_mode,
        align_corners=align_corners if interpolation_mode != 'nearest' else None
    ).squeeze(0)

    pad_h = (target_h - new_h) // 2
    pad_w = (target_w - new_w) // 2

    mean_per_channel = image.mean(dim=(1, 2), keepdim=True)  # [C,1,1]
    out = mean_per_channel.expand(C, target_h, target_w).contiguous()
    out[:, pad_h:pad_h + new_h, pad_w:pad_w + new_w] = image_resized
    return out


def _resize_bbox(bbox: np.ndarray, original_size: tuple, target_size: np.ndarray) -> np.ndarray:
    """
    bbox: xyxy
    """
    orig_h, orig_w = original_size
    target_h, target_w = float(target_size[0]), float(target_size[1])

    scale = min(target_h / float(orig_h), target_w / float(orig_w))

    new_h, new_w = int(orig_h * scale), int(orig_w * scale)
    pad_h = (int(target_h) - new_h) // 2
    pad_w = (int(target_w) - new_w) // 2

    bbox_scaled = bbox * scale
    bbox_scaled[1] += pad_h
    bbox_scaled[3] += pad_h
    bbox_scaled[0] += pad_w
    bbox_scaled[2] += pad_w
    return bbox_scaled


class SiamTrackerTrainingPairProcessorBatchCollator:
    def __init__(self, dtype: torch.dtype,
                 additional_collators: Optional[Sequence[ExtraTransform_DataCollector]] = None):
        self.dtype = dtype
        self.additional_collators = additional_collators

    def __call__(self, batch: Sequence[Mapping], collated: TrainData):
        collated.input.update({
            'z': collate_element_as_torch_tensor(batch, 'z_cropped_image').to(self.dtype),
            'x': collate_element_as_torch_tensor(batch, 'x_cropped_image').to(self.dtype),
        })

        # ✅ 把 x_used_full_image_resize 一起 collate，供主进程统计比例
        collated.miscellanies.update({
            'is_positive': collate_element_as_np_array(batch, 'is_positive'),
            'x_used_full_image_resize': collate_element_as_np_array(batch, 'x_used_full_image_resize'),
        })

        if self.additional_collators is not None:
            for additional_collator in self.additional_collators:
                additional_collator(batch, collated)


class SiamTrackerTrainingPairProcessorMainProcessLoggingHook(MainProcessDataPipeline):
    """主进程统计：输出整图缩放使用比例。

    - x_full_image_resize_ratio：当前 batch 的整图缩放比例
    - x_full_image_resize_ratio_total：从训练开始累计到当前的总比例（训练结束时即全程比例）
    """
    def __init__(self):
        # 跨 epoch 累计（主进程单实例，覆盖整个训练过程）
        self._total_resize = 0.0
        self._total_count = 0.0

    def pre_process(self, input_data: TrainData) -> TrainData:
        # 原有：正负样本比例
        is_positive = input_data.miscellanies['is_positive']
        positive_sample_ratio = (np.sum(is_positive) / len(is_positive)).item()
        get_current_metric_logger().log({'positive_pair': positive_sample_ratio})

        # ✅ 新增：整图缩放比例（batch + 全局累计）
        x_resize = input_data.miscellanies.get('x_used_full_image_resize', None)
        if x_resize is not None:
            # 当前 batch
            batch_ratio = float(np.mean(x_resize))

            # 累计（跨 epoch）
            batch_sum = float(np.sum(x_resize))
            batch_cnt = float(len(x_resize))
            self._total_resize += batch_sum
            self._total_count += batch_cnt
            total_ratio = (self._total_resize / self._total_count) if self._total_count > 0 else 0.0

            get_current_metric_logger().log({
                'x_full_image_resize_ratio': batch_ratio,
                'x_siamfc_crop_ratio': 1.0 - batch_ratio,
                'x_full_image_resize_ratio_total': total_ratio,
                'x_siamfc_crop_ratio_total': 1.0 - total_ratio,
            })

        return input_data

"""
Latent upscaling with Steppe models: raw VAE latents are normalized, padded to the window grid, upscaled by the
residual flow (Euler steps with classifier free guidance on the high frequency feature) or in one step by a
distilled student, cropped and denormalized. Long videos can be processed in overlapping temporal windows.
"""

from dataclasses import dataclass, replace
from typing import Callable, NamedTuple

import torch
import torch.nn.functional as functional

from .flux_transformer import WINDOW_SIZE as FLUX_WINDOW_SIZE
from .flux_transformer import SteppeFluxTransformer
from .h3_video_transformer import H3_LATENTS_PER_CHUNK, H3VideoUpscalerTransformer
from .latent_spaces import LatentSpace
from .wan_transformer import WINDOW_SIZE, SteppeWanTransformer

UpscalerNetwork = SteppeWanTransformer | SteppeFluxTransformer | H3VideoUpscalerTransformer
assert FLUX_WINDOW_SIZE == WINDOW_SIZE

NOISE_SCALE_SPATIAL = 1.0
NOISE_SCALE_TEMPORAL = 0.8
STUDENT_SIGMA = 1.0


@dataclass(frozen=True)
class UpscaleSettings:
    """
    hff: target high frequency feature (sharpness, [0...1]); -1 or None selects the null embedding.
    guidance: classifier free guidance scale for multi step models (positive hff vs negative hff), distilled
        guidance input for distilled models; 1 = no guidance.
    negative_hff: hff of the negative guidance branch of multi step models; None = null embedding.
    steps, shift: Euler steps and SD3 sigma shift of multi step models (ignored by single step models); None = the
        recommended values of the model (`SteppeUpscaler.resolve_settings`).
    noise_scale: initial noise temperature; None = 1.0, or 0.8 for Wan temporal only.
    temporal_window: new source latent frames per window, 0 = the whole clip at once.
    temporal_context: source latent frames of overlap before every window after the first, >= 1.
    """

    spatial: bool = True
    temporal: bool = False
    hff: float | None = -1.0
    guidance: float = 1.0
    negative_hff: float | None = None
    steps: int | None = None
    shift: float | None = None
    noise_scale: float | None = None
    seed: int = 0
    temporal_window: int = 0
    temporal_context: int = 2


def shift_sigmas(sigmas: torch.Tensor, shift: float) -> torch.Tensor:
    """
    args:
        sigmas: [...], values: [0...1], 1 is pure noise
    returns:
        shifted_sigmas: [...], values: [0...1], moved towards 1 for shift > 1 (SD3)
    """
    return shift * sigmas / (1.0 + (shift - 1.0) * sigmas)


def target_frame_count(frames: int, temporal: bool, h3_video: bool) -> int:
    if h3_video:
        if frames != 1 and (frames - 2) % H3_LATENTS_PER_CHUNK:
            raise ValueError(f"H3 video expects 2 + 5n source latent frames, got {frames}")
        if temporal and frames < 7:
            raise ValueError("H3 frame-rate upscaling requires at least 7 source latents (22 pixel frames)")
        return 2 * frames - 2 if temporal else frames
    return 2 * frames - 1 if temporal else frames


def target_size_of(
    source_size: tuple[int, int, int], spatial: bool, temporal: bool, h3_video: bool = False
) -> tuple[int, int, int]:
    frames, height, width = source_size
    scale = 2 if spatial else 1
    return target_frame_count(frames, temporal, h3_video), height * scale, width * scale


def pad_to_window_grid(latents: torch.Tensor, spatial: bool) -> torch.Tensor:
    """
    Replicate padding (bottom, right) so that the target latent grid is a multiple of the window size.

    args:
        latents: [B, C, T, H, W]
    returns:
        latents: [B, C, T, H_padded, W_padded]
    """
    multiple = WINDOW_SIZE // 2 if spatial else WINDOW_SIZE
    pad_height = -latents.shape[3] % multiple
    pad_width = -latents.shape[4] % multiple
    if pad_height == 0 and pad_width == 0:
        return latents
    return functional.pad(latents, (0, pad_width, 0, pad_height, 0, 0), mode="replicate")


def count_model_passes(model: UpscalerNetwork, settings: UpscaleSettings) -> int:
    """
    returns:
        network evaluations per sample and temporal window
    """
    if model.guided:
        return settings.steps if isinstance(model, H3VideoUpscalerTransformer) else 1
    return settings.steps * (2 if settings.guidance != 1.0 else 1)


class TemporalWindow(NamedTuple):
    source: slice
    target: slice
    keep_from: int


def temporal_windows(frames: int, settings: UpscaleSettings, h3_video: bool) -> list[TemporalWindow]:
    """Map each source window to its position in the full noise tensor and trim overlapping output."""
    target_frames = target_frame_count(frames, settings.temporal, h3_video)
    window = settings.temporal_window
    if window <= 0 or frames <= window:
        return [TemporalWindow(slice(0, frames), slice(0, target_frames), 0)]

    context = max(1, settings.temporal_context)
    ends = range(window, frames, window)
    if h3_video:
        # End each window at 2 + 5n and start at a chunk boundary so the learned phases stay aligned.
        stride = max(1, window // H3_LATENTS_PER_CHUNK) * H3_LATENTS_PER_CHUNK
        ends = range(2 + stride, frames, stride)
    windows = []
    previous_end = previous_output_end = 0
    scale = 2 if settings.temporal else 1
    for end in (*ends, frames):
        first = max(0, previous_end - context)
        if h3_video:
            first -= first % H3_LATENTS_PER_CHUNK
        target_start = scale * first
        target_end = target_frame_count(end, settings.temporal, h3_video)
        windows.append(TemporalWindow(slice(first, end), slice(target_start, target_end), previous_output_end - target_start))
        previous_end, previous_output_end = end, target_end
    return windows


def hff_inputs(value: float | None, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """
    returns:
        hff: [1], values: [0...1], hff_mask: [1], dtype: torch.bool, False = null embedding
    """
    enabled = value is not None and value >= 0
    hff = torch.full((1,), float(value) if enabled else 0.0, device=device)
    hff_mask = torch.full((1,), enabled, dtype=torch.bool, device=device)
    return hff, hff_mask


@torch.no_grad()
def sample_flow(
    model: UpscalerNetwork,
    latents_source: torch.Tensor,
    noise: torch.Tensor,
    settings: UpscaleSettings,
    on_pass: Callable[[], None],
) -> torch.Tensor:
    """
    Euler sampling of the residual flow; guidance: negative + guidance * (positive - negative).

    args:
        latents_source: [1, C, T_lr, H_lr, W_lr], normalized
        noise: [1, C, T_hr, H_hr, W_hr], noise_scale * unit gaussian
    returns:
        residual: [1, C, T_hr, H_hr, W_hr], dtype: torch.float32
    """
    device = latents_source.device
    dtype = model.dtype
    samples = noise.float()
    source = latents_source.to(dtype)
    sigmas = shift_sigmas(torch.linspace(1.0, 0.0, settings.steps + 1, device=device), settings.shift)
    positive_hff, positive_mask = hff_inputs(settings.hff, device)
    negative_hff, negative_mask = hff_inputs(settings.negative_hff, device)
    use_guidance = settings.guidance != 1.0 and not model.guided
    guidance = torch.full((1,), float(settings.guidance), device=device) if model.guided else None
    for current_sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
        sigma_batch = current_sigma.expand(1)
        velocity = model(samples.to(dtype), sigma_batch, source, positive_hff, positive_mask, guidance).float()
        on_pass()
        if use_guidance:
            negative_velocity = model(samples.to(dtype), sigma_batch, source, negative_hff, negative_mask).float()
            velocity = negative_velocity + settings.guidance * (velocity - negative_velocity)
            on_pass()
        samples = samples + (next_sigma - current_sigma) * velocity
    return samples


@torch.no_grad()
def sample_single_step(
    model: UpscalerNetwork,
    latents_source: torch.Tensor,
    noise: torch.Tensor,
    settings: UpscaleSettings,
    on_pass: Callable[[], None],
) -> torch.Tensor:
    """
    args:
        latents_source: [1, C, T_lr, H_lr, W_lr], normalized
        noise: [1, C, T_hr, H_hr, W_hr], noise_scale * unit gaussian
    returns:
        residual: [1, C, T_hr, H_hr, W_hr], dtype: torch.float32
    """
    device = latents_source.device
    dtype = model.dtype
    hff, hff_mask = hff_inputs(settings.hff, device)
    guidance = torch.full((1,), float(settings.guidance), device=device)
    sigmas = torch.full((1,), STUDENT_SIGMA, device=device)
    velocity = model(noise.to(dtype), sigmas, latents_source.to(dtype), hff, hff_mask, guidance)
    on_pass()
    return noise.float() - velocity.float()


@torch.no_grad()
def upscale_window(
    model: UpscalerNetwork,
    latents_source: torch.Tensor,
    noise: torch.Tensor,
    settings: UpscaleSettings,
    on_pass: Callable[[], None],
) -> torch.Tensor:
    """
    args:
        latents_source: [1, C, T_lr, H_lr, W_lr], normalized, padded to the window grid
        noise: [1, C, T_hr, H_hr, W_hr], noise_scale * unit gaussian
    returns:
        latents: [1, C, T_hr, H_hr, W_hr], normalized, dtype: torch.float32
    """
    single_step = model.guided and not isinstance(model, H3VideoUpscalerTransformer)
    sampler = sample_single_step if single_step else sample_flow
    residual = sampler(model, latents_source, noise, settings, on_pass)
    latents = model.from_residual(residual, latents_source)
    if isinstance(model, SteppeWanTransformer) and not settings.spatial:
        latents[:, :, 0] = latents_source[:, :, 0].float()
    return latents


@torch.no_grad()
def upscale_sample(
    model: UpscalerNetwork,
    latents_source: torch.Tensor,
    noise: torch.Tensor,
    settings: UpscaleSettings,
    on_pass: Callable[[], None],
) -> torch.Tensor:
    """
    Whole clip at once or in temporal windows: window k covers new source frames [s, e) plus `temporal_context`
    frames before them. Overlap is cropped in target coordinates using the VAE frame mapping.

    args:
        latents_source: [1, C, T_lr, H_lr, W_lr], normalized, padded to the window grid
        noise: [1, C, T_hr, H_hr, W_hr], noise_scale * unit gaussian for the whole clip
    returns:
        latents: [1, C, T_hr, H_hr, W_hr], normalized, dtype: torch.float32
    """
    windows = temporal_windows(latents_source.shape[2], settings, isinstance(model, H3VideoUpscalerTransformer))
    if len(windows) == 1:
        return upscale_window(model, latents_source, noise, settings, on_pass)
    pieces = []
    for window in windows:
        upscaled = upscale_window(
            model, latents_source[:, :, window.source], noise[:, :, window.target], settings, on_pass
        )
        pieces.append(upscaled[:, :, window.keep_from:])
    return torch.cat(pieces, dim=2)


@torch.no_grad()
def upscale_latents(
    model: UpscalerNetwork,
    latent_space: LatentSpace,
    latents: torch.Tensor,
    settings: UpscaleSettings,
    device: torch.device,
    on_pass: Callable[[], None] = lambda: None,
) -> torch.Tensor:
    """
    Every sample uses its own noise from a CPU generator seeded with seed + sample index (reproducible across
    devices).

    args:
        latents: [B, C, T, H, W], VAE latents as handed over by ComfyUI / diffusers (`LatentSpace`)
        settings: steps and shift resolved for multi step models (not None)
    returns:
        latents: [B, C, T_hr, H_hr, W_hr], VAE latents as handed over, dtype: torch.float32, on the CPU
    """
    assert latents.ndim == 5 and latents.shape[1] == latent_space.channels, (
        f"expected {latent_space.display_name} latents [B, {latent_space.channels}, T, H, W], "
        f"got {tuple(latents.shape)}"
    )
    assert settings.spatial or settings.temporal, "enable spatial and / or temporal upscaling"
    assert model.supports_temporal or not settings.temporal, "this model upscales spatially only"
    assert model.guided or (settings.steps is not None and settings.shift is not None), "resolve steps and shift"
    if settings.noise_scale is None:
        settings = replace(
            settings, noise_scale=NOISE_SCALE_SPATIAL if settings.spatial else NOISE_SCALE_TEMPORAL
        )
    h3_video = isinstance(model, H3VideoUpscalerTransformer)
    results = []
    for index in range(latents.shape[0]):
        normalized = latent_space.normalize(latents[index : index + 1].to(device))
        target_size = target_size_of(tuple(normalized.shape[2:]), settings.spatial, settings.temporal, h3_video)
        padded = pad_to_window_grid(normalized, settings.spatial)
        padded_target = target_size_of(tuple(padded.shape[2:]), settings.spatial, settings.temporal, h3_video)
        generator = torch.Generator().manual_seed(settings.seed + index)
        noise = torch.randn((1, padded.shape[1], *padded_target), generator=generator)
        noise = settings.noise_scale * noise.to(device)
        upscaled = upscale_sample(model, padded, noise, settings, on_pass)
        upscaled = upscaled[:, :, : target_size[0], : target_size[1], : target_size[2]]
        results.append(latent_space.denormalize(upscaled).cpu())
    return torch.cat(results)

"""
MiniMax-H3 video latent upscaler (2x space + 2x frame rate): the AR8 recipe window transformer (run_0016) with the
pretrain conditioning (noise level + Immerkaer hff with a learned null) and configurable size.

Window transformer on the full resolution target latent grid, frames folded into the batch: DiT adaLN-zero blocks,
shifted 8x8 windows with axial RoPE and QK-norm, a bidirectional gated depthwise temporal convolution in every block,
a full 3D window attention (8x8 over all frames) in every `spatiotemporal_every`-th block, GELU MLP with a depthwise
3x3 convolution; learned source path (residual blocks per source frame, pixel shuffle 2x, time interpolation +
zero initialized correction), chunk phase embedding. Rectified flow on the per channel normalized residual over the
aligned source (time interpolation by H3 latent time centers + bilinear 2x); the residual statistics are buffers.

Latents are normalized H3 video latents [B, 24, T, H, W] (16x spatial compression, 5 + 17n pixel frames -> 2 + 5n
latents). Three upscale modes (UPSCALE_MODES), told apart by the source / target shapes (as in the Wan 2.1 model):
- spatiotemporal: [B, 24, T_s, h, w] at 12 fps -> [B, 24, T_t, 2h, 2w] at 24 fps,
- spatial: [B, 24, T, h, w] -> [B, 24, T, 2h, 2w] (same frames),
- temporal: [B, 24, T_s, H, W] at 12 fps -> [B, 24, T_t, H, W] at 24 fps,
with output frame k at input time k / 2 (T_s = 7 -> T_t = 12 for 22 -> 39 frames, 12 -> 22 for 39 -> 73). The mode
enters as a learned embedding of the condition and selects its own residual statistics; the source path skips the
spatial upsampling / the time interpolation when the mode does not need it.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn as nn
import torch.nn.functional as functional

from .wan_transformer import PlainResidualBlock, make_group_norm, make_projection

LATENT_CHANNELS = 24
SOURCE_FRAME_STEP = 2
H3_CHUNK_FRAMES = 17
H3_LATENTS_PER_CHUNK = 5
H3_TOKEN_DROP = 3
FREQUENCY_DIM = 256
SIGMA_SCALE = 1000.0
HFF_SCALE = 1000.0
WINDOW_SIZE = 8
# Accelerator memory planning (see `plan_tiles`), measured peak bytes in units of residual stream tokens (width *
# element size): the whole grid pass per token (12.1), the input stage per token of one frame (12.2), a mixing tile
# (window attention, temporal convolution, spatiotemporal attention) per tile token (10-11) next to its row band per
# band token (4; 6 when offloaded: the next band loads meanwhile), and a feed-forward chunk per token (11).
FULL_BYTES_PER_TOKEN_DIM = 13
INPUT_BYTES_PER_TOKEN_DIM = 13
MIX_TILE_BYTES_PER_TOKEN_DIM = 11
BAND_BYTES_PER_TOKEN_DIM = 4
OFFLOADED_BAND_BYTES_PER_TOKEN_DIM = 6
FEED_FORWARD_BYTES_PER_TOKEN_DIM = 12
# Feed-forward chunk (whole frames): bounds the 4x wide hidden activations, and keeps the depthwise convolution below
# 2^31 elements, where cuDNN falls back to a kernel that is ~40x slower.
FEED_FORWARD_CHUNK_TOKENS = 65536
# Row bands this tall run within a few percent of the whole grid pass (memory to request before a pass).
PREFERRED_BAND_ROWS = 16
# Kept free for the allocator, cuDNN and attention workspaces.
MEMORY_SAFETY_FRACTION = 0.05
MEMORY_SAFETY_BYTES = 256 * 1024**2
# "tiled": the residual stream lives in system memory and the tiles use at most this much accelerator memory.
TILED_WORKSPACE_BYTES = 512 * 1024**2
# Accelerators without a free memory query.
DEFAULT_ACCELERATOR_BUDGET = 4 * 1024**3
ROPE_BASE = 100.0
TEMPORAL_OFFSETS = (-1, 0, 1)
UPSCALE_MODES = ("spatiotemporal", "spatial", "temporal")


def upscale_mode_index(source_size: tuple[int, ...], target_size: tuple[int, ...]) -> int:
    """
    args:
        source_size, target_size: (T, H, W) latent sizes (trailing dims of [B, C, T, H, W] work as well)
    returns:
        index into UPSCALE_MODES
    """
    source_frames, source_height, source_width = source_size[-3:]
    target_frames, target_height, target_width = target_size[-3:]
    is_spatial = (target_height, target_width) != (source_height, source_width)
    is_temporal = target_frames != source_frames
    if is_spatial:
        assert (target_height, target_width) == (2 * source_height, 2 * source_width), (source_size, target_size)
    if not is_spatial and not is_temporal:
        raise ValueError(f"source {source_size} and target {target_size} have the same shape")
    return UPSCALE_MODES.index("spatiotemporal" if is_spatial and is_temporal else "spatial" if is_spatial else "temporal")


@dataclass(frozen=True)
class H3VideoConfig:
    width: int
    depth: int
    head_dim: int = 64
    mlp_ratio: int = 4
    condition_dim: int = 512
    source_encoder_blocks: int = 2
    spatiotemporal_every: int = 4


def latent_time_centers(num_pixel_frames: int, frame_step: float) -> list[float]:
    """
    Mean time of the pixel frames each H3 latent covers (frames past the end are the repeated last frame).

    returns:
        centers: 2 + 5n values for num_pixel_frames = 5 + 17n, in units of output frames (frame index * frame_step)
    """
    num_chunks = math.ceil(num_pixel_frames / H3_CHUNK_FRAMES)
    centers = []
    for chunk in range(num_chunks):
        start = chunk * H3_CHUNK_FRAMES
        groups = [[start]] + [list(range(start + 1 + 4 * group, start + 5 + 4 * group)) for group in range(4)]
        for frames in groups:
            clamped = [min(frame, num_pixel_frames - 1) for frame in frames]
            centers.append(sum(clamped) / len(clamped) * frame_step)
    return centers[: len(centers) - H3_TOKEN_DROP]


def pixel_frames_of(num_latent_frames: int) -> int:
    return 5 + H3_CHUNK_FRAMES * ((num_latent_frames - 2) // H3_LATENTS_PER_CHUNK)


@lru_cache(maxsize=32)
def temporal_interpolation(source_frames: int, target_frames: int) -> tuple[list[int], list[int], list[float]]:
    """
    For every target latent: the source latents before / after its time and the linear weight of the second one.

    returns:
        first_indices, second_indices, second_weights: [target_frames] each
    """
    source_times = latent_time_centers(pixel_frames_of(source_frames), SOURCE_FRAME_STEP)
    target_times = latent_time_centers(pixel_frames_of(target_frames), 1.0)
    first_indices, second_indices, weights = [], [], []
    for time_value in target_times:
        second = next(
            (index for index, source_time in enumerate(source_times) if source_time >= time_value),
            len(source_times) - 1,
        )
        first = max(0, second - 1) if source_times[second] > time_value else second
        span = source_times[second] - source_times[first]
        weight = 0.0 if span == 0 else (time_value - source_times[first]) / span
        first_indices.append(first)
        second_indices.append(second)
        weights.append(min(max(weight, 0.0), 1.0))
    return first_indices, second_indices, weights


def resample_time(features: torch.Tensor, target_frames: int) -> torch.Tensor:
    """
    args:
        features: [B, C, T_source, H, W]
    returns:
        features: [B, C, T_target, H, W], linear interpolation between the source latents around each target time
    """
    first, second, weights = temporal_interpolation(features.shape[2], target_frames)
    weight = torch.tensor(weights, device=features.device, dtype=features.dtype)[None, None, :, None, None]
    return features[:, :, first] * (1 - weight) + features[:, :, second] * weight


def align_source(latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
    """
    Time interpolation by H3 latent time centers (temporal modes) and bilinear 2x (spatial modes).

    args:
        latents_source: [B, C, T_source, h, w]
        target_size: (T_target, H, W), H = 2h or h
    returns:
        latents_aligned: [B, C, T_target, H, W]
    """
    target_frames, target_height, target_width = target_size
    resampled = latents_source
    if target_frames != latents_source.shape[2]:
        resampled = resample_time(latents_source, target_frames)
    if (target_height, target_width) == tuple(resampled.shape[3:]):
        return resampled
    batch_size, channels, frames, height, width = resampled.shape
    folded = resampled.permute(0, 2, 1, 3, 4).reshape(batch_size * frames, channels, height, width)
    upsampled = functional.interpolate(folded, scale_factor=2, mode="bilinear", align_corners=False)
    return upsampled.reshape(batch_size, frames, channels, 2 * height, 2 * width).permute(0, 2, 1, 3, 4)


def sinusoidal_embedding(values: torch.Tensor, scale: float) -> torch.Tensor:
    """
    args:
        values: [N]
    returns:
        embedding: [N, FREQUENCY_DIM], dtype: torch.float32
    """
    half_dim = FREQUENCY_DIM // 2
    exponents = torch.arange(half_dim, device=values.device, dtype=torch.float32) / half_dim
    frequencies = torch.exp(-math.log(10000.0) * exponents)
    angles = values.float()[:, None] * scale * frequencies[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class ConditioningEncoder(nn.Module):
    """
    RMS normalized sum of MLP embeddings of the noise level and of the hff (dropped hff uses a learned null embedding)
    and a learned embedding of the upscale mode.
    """

    def __init__(self, condition_dim: int) -> None:
        super().__init__()
        self.sigma_projection = make_projection(condition_dim)
        self.hff_projection = make_projection(condition_dim)
        self.guidance_projection: nn.Sequential | None = None
        self.null_hff = nn.Parameter(torch.zeros(condition_dim))
        self.mode_embedding = nn.Embedding(len(UPSCALE_MODES), condition_dim)

    def forward(
        self, sigmas: torch.Tensor, hff: torch.Tensor, hff_mask: torch.Tensor, modes: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
            hff: [B], values: [0...1] (any value where hff_mask is False)
            hff_mask: [B], dtype: torch.bool, False = null hff
            modes: [B], dtype: torch.long, index into UPSCALE_MODES
        returns:
            condition: [B, condition_dim]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        sigma_embedding = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        hff_embedding = self.hff_projection(sinusoidal_embedding(hff.nan_to_num(0.0), HFF_SCALE).to(weight_dtype))
        hff_embedding = torch.where(hff_mask[:, None], hff_embedding, self.null_hff.to(hff_embedding.dtype)[None])
        condition = sigma_embedding + hff_embedding + self.mode_embedding(modes).to(hff_embedding.dtype)
        if self.guidance_projection is not None:
            scales = torch.ones_like(sigmas) if guidance is None else guidance
            condition = condition + self.guidance_projection(sinusoidal_embedding(scales - 1, 500.0).to(weight_dtype))
        return functional.rms_norm(condition, (condition.shape[-1],))


class SourceEncoder(nn.Module):
    """
    Learned upsampling of the source latents: residual blocks per source frame, pixel shuffle 2x (spatial modes),
    linear resampling to the target latent times plus a zero initialized correction from the two source frames around
    each target time (temporal modes).
    """

    def __init__(self, channels: int, blocks: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(LATENT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(blocks)))
        self.upsample_norm = make_group_norm(channels)
        self.upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.temporal_correction = nn.Conv2d(2 * channels, channels, 1)
        self.output = nn.Conv2d(channels, channels, 1)

    def encode_frames(self, frames: torch.Tensor, spatial: bool) -> torch.Tensor:
        """Encode whole [N,C,h,w] source frames so GroupNorm sees their full spatial extent."""
        features = self.blocks(self.input_conv(frames))
        if spatial:
            features = functional.pixel_shuffle(self.upsample(functional.silu(self.upsample_norm(features))), 2)
        return features

    def output_frames(
        self, source: torch.Tensor, target_size: tuple[int, int, int]
    ) -> Iterator[torch.Tensor]:
        """Yield [1,D,H,W] per target frame for one [1,C,T,h,w] source, retaining two encoded neighbors."""
        target_frames, height, width = target_size
        spatial = (height, width) != tuple(source.shape[-2:])

        @lru_cache(maxsize=2)
        def encoded(index: int) -> torch.Tensor:
            return self.encode_frames(source[:, :, index], spatial)

        if target_frames == source.shape[2]:
            for index in range(target_frames):
                yield self.output(encoded(index))
            return
        first, second, weights = temporal_interpolation(source.shape[2], target_frames)
        weights = source.new_tensor(weights)
        for index, (left, right) in enumerate(zip(first, second)):
            before, after = encoded(left), encoded(right)
            weight = weights[index]
            interpolated = before * (1 - weight) + after * weight
            yield self.output(interpolated + self.temporal_correction(torch.cat((before, after), dim=1)))

    def forward(self, latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, T_source, h, w]
            target_size: (T_target, H, W), H = 2h (spatial modes) or h
        returns:
            features: [B * T_target, D, H, W]
        """
        batch_size, channels, source_frames, height, width = latents_source.shape
        target_frames, target_height, target_width = target_size
        folded = latents_source.permute(0, 2, 1, 3, 4).reshape(batch_size * source_frames, channels, height, width)
        features = self.encode_frames(folded, (target_height, target_width) != (height, width))
        dim = features.shape[1]
        if target_frames == source_frames:
            output = self.output(features)
        else:
            features = features.reshape(batch_size, source_frames, dim, target_height, target_width)
            features = features.permute(0, 2, 1, 3, 4)
            first, second, _ = temporal_interpolation(source_frames, target_frames)
            interpolated = resample_time(features, target_frames)  # [B, D, T_target, H, W]
            pair = torch.cat([features[:, :, first], features[:, :, second]], dim=1)  # [B, 2D, T_target, H, W]
            pair = pair.permute(0, 2, 1, 3, 4).reshape(batch_size * target_frames, 2 * dim, target_height, target_width)
            interpolated = interpolated.permute(0, 2, 1, 3, 4).reshape(
                batch_size * target_frames, dim, target_height, target_width
            )
            output = self.output(interpolated + self.temporal_correction(pair))
        return output


def axial_rope_tables(coordinates: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Axial rotary tables: the head_dim / 2 rotation pairs are split equally between the coordinate axes (the remainder
    is not rotated).

    args:
        coordinates: [L, A], float
    returns:
        cosine, sine: [L, head_dim / 2]
    """
    pairs = head_dim // 2
    axes = coordinates.shape[1]
    per_axis = pairs // axes
    frequencies = ROPE_BASE ** (-torch.arange(per_axis, dtype=torch.float32) / per_axis)
    angles = torch.cat([coordinates[:, axis : axis + 1] * frequencies[None] for axis in range(axes)], dim=1)
    angles = functional.pad(angles, (0, pairs - angles.shape[1]))
    return angles.cos(), angles.sin()


def swap_pairs(features: torch.Tensor) -> torch.Tensor:
    """(x0, x1, x2, x3, ...) -> (x1, x0, x3, x2, ...) along the last dim."""
    return features.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)


class RopeScales:
    """
    QK-norm weight and interleaved RoPE folded into two per position tables, for queries and keys together:
    rope(rms(x) * w) = rms(x) * (w cos) + swap(rms(x)) * (swap(w) sin_signed), with sin_signed = (-s, s) per pair.
    """

    def __init__(
        self, cosine: torch.Tensor, sine: torch.Tensor, query_weight: torch.Tensor, key_weight: torch.Tensor,
        eps: float,
    ) -> None:
        """
        args:
            cosine, sine: [L, Dh / 2], float32
            query_weight, key_weight: [Dh]
        """
        dtype = query_weight.dtype
        weights = torch.stack((query_weight, key_weight)).float()  # [2, Dh]
        cosine_full = cosine.to(weights.device).repeat_interleave(2, dim=-1)  # [L, Dh]
        sine = sine.to(weights.device)
        sine_signed = torch.stack((-sine, sine), dim=-1).flatten(-2)
        # [L, 2 (query, key), 1 (heads), Dh]
        self.direct = (cosine_full[:, None] * weights[None]).to(dtype)[:, :, None]
        self.swapped = (sine_signed[:, None] * swap_pairs(weights)[None]).to(dtype)[:, :, None]
        self.eps = eps

    def __call__(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        args:
            qkv: [B, L, 3, heads, Dh]
        returns:
            query, key: [B, L, heads, Dh] (views, last dim contiguous)
        """
        query_key = qkv[:, :, :2]
        # A vector norm reduction is several times faster than rms_norm on rows of one head.
        inverse = torch.linalg.vector_norm(query_key, dim=-1, keepdim=True, dtype=torch.float32)
        inverse = torch.rsqrt(inverse.square_().div_(query_key.shape[-1]).add_(self.eps)).to(query_key.dtype)
        normalized = query_key * inverse
        del inverse
        rotated = normalized * self.direct
        rotated.addcmul_(swap_pairs(normalized), self.swapped)
        return rotated[:, :, 0], rotated[:, :, 1]


def window_grid(size: int) -> torch.Tensor:
    """
    returns:
        coordinates: [size * size, 2] (row, column), float
    """
    grid = torch.meshgrid(torch.arange(size), torch.arange(size), indexing="ij")
    return torch.stack(grid, dim=-1).reshape(-1, 2).float()


def modulate_windows(shift: torch.Tensor, normed: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    shift + normed * scale as a contiguous tensor in the (permuted) layout of `normed`: the window gather of the
    attention inputs fused into the modulation.
    """
    if torch.compiler.is_compiling():
        return torch.addcmul(shift, normed, scale).contiguous()  # Inductor fuses it; it rejects out=
    windows = normed.new_empty(normed.shape)
    return torch.addcmul(shift, normed, scale, out=windows)


def broadcast_windows(modulation: torch.Tensor) -> torch.Tensor:
    """[N, 1, 1, D] -> [N, 1, 1, 1, 1, D], broadcasts over window partitioned tokens [N, rows, columns, w, w, D]."""
    return modulation[:, :, :, None, None]


class TemporalConvolution(nn.Module):
    """
    Bidirectional gated depthwise temporal convolution (zero padding): out_t = W_o (silu(g_t) * sum_o w_o v_{t+o}).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.input = nn.Linear(dim, 2 * dim)
        self.weight = nn.Parameter(torch.empty(len(TEMPORAL_OFFSETS), dim))
        self.output = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor, num_frames: int) -> torch.Tensor:
        """
        args:
            tokens: [B * T, H, W, D]
        returns:
            mixed: [B * T, H, W, D]
        """
        assert TEMPORAL_OFFSETS == (-1, 0, 1)
        count, height, width, dim = tokens.shape
        projected = self.input(tokens).view(count // num_frames, num_frames, height, width, 2 * dim)
        gate, value = projected[..., :dim], projected[..., dim:]
        mixed = value * self.weight[1]
        mixed[:, 1:].addcmul_(value[:, :-1], self.weight[0])
        mixed[:, :-1].addcmul_(value[:, 1:], self.weight[2])
        mixed.mul_(functional.silu(gate))
        return self.output(mixed.reshape(count, height, width, dim))


class SpatiotemporalWindowAttention(nn.Module):
    """
    Full 3D window attention: a (shifted) WINDOW_SIZE window over all frames of the clip (bidirectional), 3-axis RoPE
    (frame, row, column), QK-norm.
    """

    def __init__(self, dim: int, head_dim: int) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.heads = dim // head_dim
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(head_dim, eps=1e-6)

    def rotary_tables(self, frames: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        grid = window_grid(WINDOW_SIZE)
        time = torch.arange(frames).repeat_interleave(len(grid))[:, None]
        coordinates = torch.cat((time, grid.repeat(frames, 1)), dim=1)
        cosine, sine = axial_rope_tables(coordinates, self.head_dim)
        return cosine.to(device), sine.to(device)

    def rope_scales(self, frames: int, device: torch.device) -> RopeScales:
        cosine, sine = self.rotary_tables(frames, device)
        return RopeScales(cosine, sine, self.query_norm.weight, self.key_norm.weight, self.query_norm.eps)

    def forward(
        self, tokens: torch.Tensor, normed: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor,
        gate: torch.Tensor, num_frames: int, rope: RopeScales,
    ) -> None:
        """
        Adds gate * attention(normed * scale + shift) to `tokens` in place.

        args:
            tokens: [B * T, H, W, D], H and W multiples of WINDOW_SIZE (may be a strided view)
            normed: [B * T, H, W, D], layer normalized tokens
            shift, scale, gate: [B * T, 1, 1, D] (scale includes the + 1)
        """
        window = WINDOW_SIZE
        count, height, width, dim = tokens.shape
        batch_size, rows, columns = count // num_frames, height // window, width // window

        def split(features: torch.Tensor) -> torch.Tensor:
            # [B, T, rows, w, columns, w, D] -> [B, rows, columns, T, w, w, D]
            return features.view(batch_size, num_frames, rows, window, columns, window, -1).permute(0, 2, 4, 1, 3, 5, 6)

        def per_frame(modulation: torch.Tensor) -> torch.Tensor:
            # [B * T, 1, 1, D] -> [B, 1, 1, T, 1, 1, D]
            return modulation.view(batch_size, 1, 1, num_frames, 1, 1, dim)

        # The window gather of the inputs is fused into the modulation.
        windows = modulate_windows(per_frame(shift), split(normed), per_frame(scale))
        length = num_frames * window**2
        qkv = self.qkv(windows.view(-1, length, dim)).view(-1, length, 3, self.heads, self.head_dim)
        del windows
        query, key = rope(qkv)
        query, key, value = query.transpose(1, 2), key.transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        # Bound score allocations on backends that materialize the attention matrix. Splitting
        # queries preserves the entire sequence of keys and values for each output.
        query_chunk = max(1, (64 * 1024**2) // (4 * query.shape[0] * self.heads * length))
        if query_chunk < length and not (
            query.is_cuda and torch.backends.cuda.can_use_flash_attention(
                torch.backends.cuda.SDPAParams(query, key, value, None, 0.0, False, False)
            )
        ):
            attended = query.new_empty(query.shape)
            for first in range(0, length, query_chunk):
                part = slice(first, first + query_chunk)
                attended[:, :, part] = functional.scaled_dot_product_attention(query[:, :, part], key, value)
        else:
            attended = functional.scaled_dot_product_attention(query, key, value)
        del query, key, value, qkv
        attended = self.output(attended.transpose(1, 2).reshape(-1, length, dim))
        # The window scatter of the outputs is fused into the gated residual update.
        attended = attended.view(batch_size, rows, columns, num_frames, window, window, dim)
        split(tokens).addcmul_(per_frame(gate), attended)


class TransformerBlock(nn.Module):
    """
    DiT block with adaLN-zero: (shifted, mask-free) window self-attention with axial RoPE and QK-norm, the temporal
    convolution, optionally a full spatiotemporal window attention, GELU MLP with a depthwise 3x3 convolution.

    The sublayers update the residual stream in place. Window attention, the temporal convolution and the
    spatiotemporal attention (`_mix`) need whole windows over all frames; the feed-forward needs whole frames or row
    bands with a one row halo (3x3 convolution).
    """

    def __init__(self, config: H3VideoConfig, shifted: bool, spatiotemporal: bool) -> None:
        super().__init__()
        dim = config.width
        hidden = config.mlp_ratio * dim
        self.head_dim = config.head_dim
        self.heads = dim // config.head_dim
        self.shift = WINDOW_SIZE // 2 if shifted else 0
        self.num_sublayers = 4 if spatiotemporal else 3
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 3 * self.num_sublayers * dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        cosine, sine = axial_rope_tables(window_grid(WINDOW_SIZE), config.head_dim)
        self.register_buffer("rope_cos", cosine, persistent=False)
        self.register_buffer("rope_sin", sine, persistent=False)
        self.temporal = TemporalConvolution(dim)
        self.spatiotemporal = SpatiotemporalWindowAttention(dim, config.head_dim) if spatiotemporal else None
        self.feed_forward_input = nn.Linear(dim, hidden)
        self.feed_forward_conv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.feed_forward_output = nn.Linear(hidden, dim)

    def modulations(self, condition: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """
        returns:
            (shift, scale + 1, gate) per sublayer (attention, temporal, feed-forward, spatiotemporal), [B * T, 1, 1, D]
        """
        chunks = self.modulation(condition)[:, None, None, :].chunk(3 * self.num_sublayers, dim=-1)
        return tuple(chunk + 1 if index % 3 == 1 else chunk for index, chunk in enumerate(chunks))

    def rope_scales(self, num_frames: int, device: torch.device) -> tuple[RopeScales, RopeScales | None]:
        spatial = RopeScales(self.rope_cos, self.rope_sin, self.query_norm.weight, self.key_norm.weight, self.query_norm.eps)
        spatiotemporal = self.spatiotemporal.rope_scales(num_frames, device) if self.spatiotemporal is not None else None
        return spatial, spatiotemporal

    def _attention(
        self, tokens: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, gate: torch.Tensor, rope: RopeScales
    ) -> None:
        """
        Adds the gated window attention to tokens [N, H, W, D] in place (unshifted windows; may be a strided view).
        """
        window = WINDOW_SIZE
        count, height, width, dim = tokens.shape
        rows, columns = height // window, width // window

        def split(features: torch.Tensor) -> torch.Tensor:
            # [N, rows, w, columns, w, D] -> [N, rows, columns, w, w, D]
            return features.view(features.shape[0], rows, window, columns, window, -1).permute(0, 1, 3, 2, 4, 5)

        windows = modulate_windows(broadcast_windows(shift), split(self.norm(tokens)), broadcast_windows(scale))
        qkv = self.qkv(windows.view(-1, window**2, dim)).view(-1, window**2, 3, self.heads, self.head_dim)
        del windows
        query, key = rope(qkv)
        attended = functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        )
        del query, key, qkv
        attended = self.attention_output(attended.transpose(1, 2).reshape(-1, window**2, dim))
        attended = attended.view(count, rows, columns, window, window, dim)
        split(tokens).addcmul_(broadcast_windows(gate), attended)

    def _temporal_mixing(
        self, tokens: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, gate: torch.Tensor, num_frames: int
    ) -> None:
        tokens.addcmul_(gate, self.temporal(torch.addcmul(shift, self.norm(tokens), scale), num_frames))

    def _feed_forward(self, tokens: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """
        args:
            tokens: [N, H, W, D]
        returns:
            output: [N, H, W, D], without gate and residual (zero padding at the edges of `tokens`)
        """
        hidden = self.feed_forward_input(torch.addcmul(shift, self.norm(tokens), scale)).permute(0, 3, 1, 2)
        hidden = self.feed_forward_conv(hidden).permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def _mix(
        self, tokens: torch.Tensor, modulation: tuple[torch.Tensor, ...], num_frames: int,
        rope: tuple[RopeScales, RopeScales | None],
    ) -> None:
        """
        Window attention, temporal convolution and spatiotemporal attention, in place on tokens [B * T, H, W, D]
        (already rolled for shifted blocks; whole windows over all frames; may be a strided view).
        """
        self._attention(tokens, *modulation[0:3], rope[0])
        self._temporal_mixing(tokens, *modulation[3:6], num_frames)
        if self.spatiotemporal is not None:
            self._spatiotemporal_attention(tokens, *modulation[9:12], num_frames, rope[1])

    def _spatiotemporal_attention(
        self, tokens: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor, gate: torch.Tensor, num_frames: int,
        rope: RopeScales,
    ) -> None:
        self.spatiotemporal(tokens, self.norm(tokens), shift, scale, gate, num_frames, rope)

    def forward(self, tokens: torch.Tensor, condition: torch.Tensor, num_frames: int) -> torch.Tensor:
        """Whole grid at once (reference path). tokens: [B * T, H, W, D], updated in place and returned."""
        modulation = self.modulations(condition)
        rope = self.rope_scales(num_frames, tokens.device)
        if self.shift:
            rolled = torch.roll(tokens, (-self.shift, -self.shift), dims=(1, 2))
            self._mix(rolled, modulation, num_frames, rope)
            tokens.copy_(torch.roll(rolled, (self.shift, self.shift), dims=(1, 2)))
            del rolled
        else:
            self._mix(tokens, modulation, num_frames, rope)
        shift, scale, gate = modulation[6:9]
        count, height, width, _ = tokens.shape
        frames = max(1, FEED_FORWARD_CHUNK_TOKENS // (height * width))
        for first in range(0, count, frames):
            part = slice(first, first + frames)
            tokens[part].addcmul_(gate[part], self._feed_forward(tokens[part], shift[part], scale[part]))
        return tokens

    def forward_planned(
        self, stream: "ResidualStream", condition: torch.Tensor, num_frames: int, plan: "TilePlan"
    ) -> None:
        """
        Update the residual stream in one sweep of row bands (all frames, whole windows; split into column tiles if
        needed). The feed-forward of a row runs once the row and both neighbors are mixed (3x3 convolution, zero
        padding at the grid edges), so each block reads and writes every row of the stream once.
        """
        count, height = stream.count, stream.height
        modulation = self.modulations(condition)
        rope = self.rope_scales(num_frames, condition.device)
        shift = self.shift
        feed_forward_shift, feed_forward_scale, gate = modulation[6:9]
        # Mixed rows [B * T, 1, W, D] that still have to pass the feed-forward or serve as its halo.
        mixed: dict[int, torch.Tensor] = {}
        done = [False] * height

        def available(row: int) -> bool:
            return row < 0 or row >= height or row in mixed

        def feed_forward(first: int, end: int) -> None:
            top, bottom = int(first > 0), int(end < height)
            patch = torch.cat([mixed[row] for row in range(first - top, end + bottom)], dim=1)
            core = patch[:, top : top + end - first]
            for start in range(0, count, plan.feed_forward_frames):
                part = slice(start, start + plan.feed_forward_frames)
                hidden = self._feed_forward(patch[part], feed_forward_shift[part], feed_forward_scale[part])
                core[part].addcmul_(gate[part], hidden[:, top : top + end - first])
                del hidden
            stream.write(first, core)
            for row in range(first, end):
                done[row] = True

        starts = range(0, height, plan.band_rows)
        # Shifted windows wrap around the grid exactly as torch.roll does.
        ranges = [(start + shift, min(start + plan.band_rows, height) + shift) for start in starts]
        for (first, end), band in zip(ranges, stream.read_all(ranges)):
            if shift:
                band = torch.roll(band, -shift, dims=2)
            for column in range(0, stream.width, plan.tile_columns):
                self._mix(band[:, :, column : column + plan.tile_columns], modulation, num_frames, rope)
            if shift:
                band = torch.roll(band, shift, dims=2)
            rows = [row % height for row in range(first, end)]
            for index, row in enumerate(rows):
                mixed[row] = band[:, index : index + 1]
            del band
            candidates = sorted({row + offset for row in rows for offset in (-1, 0, 1)} & set(range(height)))
            ready = [
                row for row in candidates if row in mixed and not done[row] and available(row - 1) and available(row + 1)
            ]
            run_start = None
            for index, row in enumerate(ready):
                if run_start is None:
                    run_start = row
                if index + 1 == len(ready) or ready[index + 1] != row + 1:
                    feed_forward(run_start, row + 1)
                    run_start = None
            for row in list(mixed):
                if done[row] and (row == 0 or done[row - 1]) and (row == height - 1 or done[row + 1]):
                    del mixed[row]
                elif mixed[row]._base is not None:
                    mixed[row] = mixed[row].clone()  # release the band
        assert all(done) and not mixed


def available_memory(device: torch.device) -> int:
    """Free accelerator memory in bytes, including blocks cached by the PyTorch allocator."""
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
    if device.type == "xpu" and hasattr(torch.xpu, "mem_get_info"):
        free, _ = torch.xpu.mem_get_info(device)
        return free + torch.xpu.memory_reserved(device) - torch.xpu.memory_allocated(device)
    if device.type == "mps":
        return max(0, torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory())
    if device.type == "cpu":
        return 1 << 62
    return DEFAULT_ACCELERATOR_BUDGET


@dataclass(frozen=True)
class TilePlan:
    """
    How one network pass is split. offload: the residual stream lives in pinned system memory. band_rows (multiple of
    WINDOW_SIZE) x tile_columns: the tiles of window attention, temporal convolution and spatiotemporal attention, over
    all frames; bands of band_rows rows also feed the output head. feed_forward_frames: frames per feed-forward chunk
    of a run of rows (at most band_rows + 1 rows plus their halo).
    """

    offload: bool
    band_rows: int
    tile_columns: int
    feed_forward_frames: int


def plan_tiles(
    count: int, height: int, width: int, dim: int, element_size: int, budget: int, force_offload: bool = False
) -> TilePlan:
    """
    The largest tiles whose activations fit in `budget` bytes, next to the residual stream if it fits as well.

    args:
        count: B * T frames of the residual stream [B * T, H, W, D]
    """
    token_bytes = dim * element_size
    stream_bytes = count * height * width * token_bytes

    def band_bytes(rows: int, columns: int, offload: bool) -> int:
        band = OFFLOADED_BAND_BYTES_PER_TOKEN_DIM if offload else BAND_BYTES_PER_TOKEN_DIM
        return count * rows * (band * width + MIX_TILE_BYTES_PER_TOKEN_DIM * columns) * token_bytes

    # One window row in tiles of one window column, or the input stage of one frame.
    input_bytes = INPUT_BYTES_PER_TOKEN_DIM * height * width * token_bytes
    rows = min(height, WINDOW_SIZE)
    offload = force_offload or stream_bytes + max(band_bytes(rows, WINDOW_SIZE, False), input_bytes) > budget
    workspace = budget - (0 if offload else stream_bytes)

    window_rows = workspace // band_bytes(WINDOW_SIZE, width, offload)
    if window_rows >= 1:
        band_rows, tile_columns = min(height, window_rows * WINDOW_SIZE), width
    else:
        # A band of one window row is loaded whole and runs in column tiles.
        band_rows = rows
        spare = workspace - band_bytes(rows, 0, offload)
        window_tile_bytes = count * rows * WINDOW_SIZE * MIX_TILE_BYTES_PER_TOKEN_DIM * token_bytes
        tile_columns = min(width, max(1, spare // window_tile_bytes) * WINDOW_SIZE)

    # Feed-forward chunks: frames of a run of at most band_rows + 1 rows plus halo, next to the band and the run.
    patch_tokens = (min(height, band_rows + 1) + 2) * width
    spare = workspace - band_bytes(band_rows, 0, offload) - count * patch_tokens * token_bytes
    frames = min(count, FEED_FORWARD_CHUNK_TOKENS // patch_tokens, spare // (FEED_FORWARD_BYTES_PER_TOKEN_DIM * token_bytes * patch_tokens))
    return TilePlan(offload, band_rows, tile_columns, max(1, frames))


class ResidualStream:
    """
    The residual stream of one pass, [B * T, H, W, D] logically, stored row major as [H, B * T, W, D] so that a band
    of rows is one contiguous block, on the accelerator or in pinned system memory (`offload`). Offloaded bands move
    on a copy stream: the next band loads while the current one computes.
    """

    def __init__(
        self, count: int, height: int, width: int, dim: int, dtype: torch.dtype, device: torch.device, offload: bool
    ) -> None:
        self.count, self.height, self.width = count, height, width
        self.device = device
        self.offload = offload
        shape = (height, count, width, dim)
        asynchronous = offload and device.type == "cuda"
        if offload:
            self.data = torch.empty(shape, dtype=dtype, pin_memory=asynchronous)
        else:
            self.data = torch.empty(shape, dtype=dtype, device=device)
        self.copy_stream = torch.cuda.Stream(device) if asynchronous else None

    def row_slices(self, start: int, end: int) -> list[slice]:
        """Rows [start, end) of the grid wrapped around its height (start < height)."""
        if end <= self.height:
            return [slice(start, end)]
        return [slice(start, self.height), slice(0, end - self.height)]

    def _load(self, start: int, end: int) -> tuple[list[torch.Tensor], torch.cuda.Event | None]:
        parts = [self.data[rows] for rows in self.row_slices(start, end)]
        if not self.offload:
            return parts, None
        if self.copy_stream is None:
            return [part.to(self.device) for part in parts], None
        with torch.cuda.stream(self.copy_stream):
            parts = [part.to(self.device, non_blocking=True) for part in parts]
            loaded = torch.cuda.Event()
            loaded.record(self.copy_stream)
        return parts, loaded

    def _band(self, parts: list[torch.Tensor], loaded: torch.cuda.Event | None) -> torch.Tensor:
        if loaded is not None:
            compute = torch.cuda.current_stream(self.device)
            compute.wait_event(loaded)
            for part in parts:
                part.record_stream(compute)
        rows = parts[0] if len(parts) == 1 else torch.cat(parts)
        return rows.permute(1, 0, 2, 3).contiguous()

    def read(self, start: int, end: int) -> torch.Tensor:
        """
        returns:
            band: [B * T, end - start, W, D] on the device, contiguous (rows wrap around the grid)
        """
        return self._band(*self._load(start, end))

    def read_all(self, ranges: list[tuple[int, int]]) -> Iterator[torch.Tensor]:
        """`read` of every range in turn, each loading while the previous band computes."""
        pending = self._load(*ranges[0]) if ranges else None
        for index in range(len(ranges)):
            current = pending
            if index + 1 < len(ranges):
                pending = self._load(*ranges[index + 1])
            yield self._band(*current)
            del current

    def write(self, start: int, band: torch.Tensor) -> None:
        """Store band [B * T, rows, W, D] at rows [start, start + rows) (wrapping around the grid)."""
        rows = band.permute(1, 0, 2, 3)
        offset = 0
        for target in self.row_slices(start, start + band.shape[1]):
            length = target.stop - target.start
            part = rows[offset : offset + length]
            offset += length
            if self.copy_stream is None:
                self.data[target].copy_(part)
                continue
            part = part.contiguous()
            # Loads of later bands queue behind this store on the copy stream.
            self.copy_stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.copy_stream):
                self.data[target].copy_(part, non_blocking=True)
            part.record_stream(self.copy_stream)

    def write_frame(self, index: int, frame: torch.Tensor) -> None:
        """Store frame [H, W, D] at stream index `index`."""
        self.data[:, index].copy_(frame)


class H3VideoUpscalerTransformer(nn.Module):
    """
    The upscaler: 3x3 convolution stem on [noisy residual, aligned source] + learned source path + chunk phase
    embedding, `depth` blocks alternating regular and shifted windows, and an adaLN output head.

    tiling: "auto" plans the pass for the free accelerator memory (whole grid, row bands, or row bands with the residual
    stream in system memory), "tiled" keeps the residual stream in system memory and uses small tiles (lowest VRAM),
    "full" runs the whole grid at once.
    """

    supports_temporal = True

    def __init__(self, config: H3VideoConfig, guided: bool) -> None:
        super().__init__()
        self.config = config
        self.guided = guided
        self.tiling = "auto"
        # Optional callable device -> free bytes (e.g. ComfyUI's memory management); default: `available_memory`.
        self.free_memory = None
        dim = config.width
        self.conditioning = ConditioningEncoder(config.condition_dim)
        if guided:
            self.conditioning.guidance_projection = make_projection(config.condition_dim)
        self.phase_embedding = nn.Embedding(H3_LATENTS_PER_CHUNK, dim)
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(dim, config.source_encoder_blocks)
        every = config.spatiotemporal_every
        self.blocks = nn.ModuleList(
            TransformerBlock(config, shifted=index % 2 == 1, spatiotemporal=every > 0 and index % every == every - 1)
            for index in range(config.depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)
        shape = (len(UPSCALE_MODES), LATENT_CHANNELS)
        self.register_buffer("residual_mean", torch.empty(shape))
        self.register_buffer("residual_std", torch.empty(shape))

    @property
    def dtype(self) -> torch.dtype:
        return self.input_conv.weight.dtype

    def full_bytes(self, tokens: int) -> int:
        """Activation memory of the whole grid pass (`tiling` "full")."""
        return FULL_BYTES_PER_TOKEN_DIM * tokens * self.config.width * self.input_conv.weight.element_size()

    def memory_budget(self, device: torch.device) -> int:
        free = self.free_memory(device) if self.free_memory is not None else available_memory(device)
        budget = int(free * (1 - MEMORY_SAFETY_FRACTION)) - MEMORY_SAFETY_BYTES
        if self.tiling == "tiled":
            budget = min(budget, TILED_WORKSPACE_BYTES)
        return max(0, budget)

    def plan(self, count: int, height: int, width: int, device: torch.device) -> TilePlan | None:
        """
        returns:
            the tile plan of a pass over [count, height, width] tokens, None for the whole grid at once
        """
        if self.tiling == "full":
            return None
        budget = self.memory_budget(device)
        tokens = count * height * width
        if self.tiling == "auto" and self.full_bytes(tokens) <= budget:
            return None
        element_size = self.input_conv.weight.element_size()
        return plan_tiles(count, height, width, self.config.width, element_size, budget, self.tiling == "tiled")

    def activation_bytes(self, frames: int, height: int, width: int) -> int:
        """
        Accelerator memory to free before a pass over [frames, height, width] target latents. "auto": the whole grid
        pass, or the stream next to bands of PREFERRED_BAND_ROWS rows if that is less (as fast, within a few percent);
        the pass then plans for the memory actually free. Includes the sampler tensors.
        """
        tokens = frames * height * width
        sampler = tokens * LATENT_CHANNELS * 24
        if self.tiling == "tiled":
            return TILED_WORKSPACE_BYTES + sampler
        full = self.full_bytes(tokens)
        if self.tiling == "full":
            return full + sampler
        token_bytes = self.config.width * self.input_conv.weight.element_size()
        rows = min(height, PREFERRED_BAND_ROWS)
        band = frames * rows * width * (BAND_BYTES_PER_TOKEN_DIM + MIX_TILE_BYTES_PER_TOKEN_DIM) * token_bytes
        banded = tokens * token_bytes + max(band, INPUT_BYTES_PER_TOKEN_DIM * height * width * token_bytes)
        return min(full, banded) + sampler

    def residual_statistics(
        self, source_shape: tuple[int, ...], target_shape: tuple[int, ...]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        returns:
            mean, std: [1, C, 1, 1, 1] of the upscale mode of these shapes
        """
        mode = upscale_mode_index(tuple(source_shape), tuple(target_shape))
        view = (1, LATENT_CHANNELS, 1, 1, 1)
        return self.residual_mean[mode].view(view), self.residual_std[mode].view(view)

    def from_residual(self, residual: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
        target_size = tuple(residual.shape[2:])
        aligned = align_source(latents_source.float(), target_size)
        mean, std = self.residual_statistics(latents_source.shape, target_size)
        return aligned + mean + std * residual.float()

    def forward(
        self,
        noisy_residual: torch.Tensor,
        sigmas: torch.Tensor,
        latents_source: torch.Tensor,
        hff: torch.Tensor,
        hff_mask: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            guidance: optional [B] distilled HFF guidance scale, default 1
            noisy_residual: [B, C, T, H, W] (flow space), H and W divisible by WINDOW_SIZE
            sigmas: [B], values: [0...1], 1 is pure noise
            latents_source: [B, C, T_source, h, w]; the shapes select the upscale mode (h = H / 2 spatial modes, h = H
                temporal; T_source = T spatial, (T + 2) / 2 in temporal modes)
            hff: [B], values: [0...1]
            hff_mask: [B], dtype: torch.bool, False = null hff
        returns:
            velocity: [B, C, T, H, W] (noise - residual)
        """
        batch_size, channels, num_frames, height, width = noisy_residual.shape
        count = batch_size * num_frames
        target_size = (num_frames, height, width)
        device = noisy_residual.device
        mode = upscale_mode_index(tuple(latents_source.shape), target_size)
        modes = torch.full((batch_size,), mode, dtype=torch.long, device=device)
        condition = self.conditioning(sigmas, hff, hff_mask, modes, guidance).repeat_interleave(num_frames, dim=0)  # [B * T, D_c]
        latents_source = latents_source.to(noisy_residual.dtype)
        stacked = torch.cat([noisy_residual, align_source(latents_source, target_size)], dim=1)  # [B, 2C, T, H, W]
        folded = stacked.permute(0, 2, 1, 3, 4).reshape(count, 2 * channels, height, width)
        del stacked
        phases = torch.arange(num_frames, device=device) % H3_LATENTS_PER_CHUNK
        phase = self.phase_embedding(phases.repeat(batch_size))[:, None, None, :]
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        plan = self.plan(count, height, width, device)
        if plan is None:
            features = self.input_conv(folded) + self.source_encoder(latents_source, target_size)
            tokens = features.permute(0, 2, 3, 1).contiguous()
            del features
            tokens += phase
            for block in self.blocks:
                tokens = block(tokens, condition, num_frames)
            velocity = self.output(torch.addcmul(shift, self.output_norm(tokens), scale + 1))
            return velocity.reshape(batch_size, num_frames, height, width, channels).permute(0, 4, 1, 2, 3)

        stream = ResidualStream(count, height, width, self.config.width, folded.dtype, device, plan.offload)
        for batch in range(batch_size):
            source = latents_source[batch : batch + 1]
            for frame, encoded in enumerate(self.source_encoder.output_frames(source, target_size)):
                index = batch * num_frames + frame
                features = self.input_conv(folded[index : index + 1]) + encoded
                stream.write_frame(index, (features.permute(0, 2, 3, 1) + phase[index : index + 1])[0])
        del features, encoded
        for block in self.blocks:
            block.forward_planned(stream, condition, num_frames, plan)
        velocity = folded.new_empty((count, height, width, channels))
        ranges = [(start, min(start + plan.band_rows, height)) for start in range(0, height, plan.band_rows)]
        for (start, end), band in zip(ranges, stream.read_all(ranges)):
            velocity[:, start:end] = self.output(torch.addcmul(shift, self.output_norm(band), scale + 1))
        del stream
        return velocity.reshape(batch_size, num_frames, height, width, channels).permute(0, 4, 1, 2, 3)

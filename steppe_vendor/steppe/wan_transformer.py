"""
Steppe Wan 2.1 latent upscaler network (inference only): plain window transformer on the full resolution latent
grid with adaLN-zero blocks, shifted 8x8 window attention with relative position bias and QK-norm, causal gated
depthwise temporal convolution, GELU MLP with a depthwise 3x3 convolution, RMS normalized condition vector,
learned source path and residual flow parameterization.

The same network serves both model kinds: the multi step flow model (velocity at any sigma, classifier free
guidance on the high frequency feature) and the single step students (extra guidance condition, always sigma 1).
Spatial attention and feed forward run in chunks of frames and the temporal convolution in chunks of rows, which
keeps long videos within memory without changing the result.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as functional

LATENT_CHANNELS = 16
WINDOW_SIZE = 8
FREQUENCY_DIM = 256
SIGMA_SCALE = 1000.0
HFF_SCALE = 1000.0
GUIDANCE_SCALE = 500.0
MAX_NORM_GROUPS = 32
TEMPORAL_KERNEL = 2
# tokens per chunk of frames / band of rows of the attention, temporal convolution and feed forward
TOKENS_PER_CHUNK = 16384
# target tokens per chunk of frames streamed through all blocks (bounds the residual stream of long videos)
STREAM_TOKENS_PER_CHUNK = 131072
# memory estimate: band activations in units of TOKENS_PER_CHUNK * mlp_hidden, sampler bytes per latent value
BAND_ACTIVATION_FACTOR = 3
SAMPLER_BYTES_PER_VALUE_SINGLE_STEP = 12
SAMPLER_BYTES_PER_VALUE_FLOW = 20

RESIDUAL_STD_SPATIAL = (
    0.129, 0.221, 0.170, 0.153, 0.334, 0.249, 0.156, 0.212,
    0.141, 0.161, 0.131, 0.228, 0.207, 0.338, 0.140, 0.214,
)
RESIDUAL_STD_TEMPORAL = (
    0.211, 0.360, 0.248, 0.285, 0.417, 0.349, 0.236, 0.299,
    0.222, 0.302, 0.218, 0.387, 0.375, 0.469, 0.244, 0.300,
)


@dataclass(frozen=True)
class WanTransformerConfig:
    width: int = 1024
    depth: int = 24
    head_dim: int = 64
    mlp_hidden: int = 4096
    condition_dim: int = 512
    source_encoder_width: int = 512
    source_encoder_blocks: int = 2


def causal_frame_indices(source_frames: int, target_frames: int, device: torch.device) -> torch.Tensor:
    """
    Source latent frame of each target latent frame for the causal Wan VAE: target frame j <- source frame
    ceil(j / 2).

    returns:
        indices: [T_hr], dtype: torch.long
    """
    if target_frames == source_frames:
        return torch.arange(target_frames, device=device)
    assert target_frames - 1 == 2 * (source_frames - 1), (source_frames, target_frames)
    return torch.div(torch.arange(target_frames, device=device) + 1, 2, rounding_mode="floor")


def align_source(latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
    """
    Causal frame index alignment and bilinear spatial resize of the source latents to the target grid.

    args:
        latents_source: [B, C, T_lr, H_lr, W_lr]
        target_size: (T_hr, H_hr, W_hr)
    returns:
        latents_aligned: [B, C, T_hr, H_hr, W_hr]
    """
    if target_size[0] != latents_source.shape[2]:
        indices = causal_frame_indices(latents_source.shape[2], target_size[0], latents_source.device)
        latents_source = latents_source.index_select(2, indices)
    if tuple(target_size[1:]) != tuple(latents_source.shape[3:]):
        latents_source = functional.interpolate(
            latents_source, size=target_size, mode="trilinear", align_corners=False
        )
    return latents_source


def residual_scale(
    source_shape: torch.Size, target_size: tuple[int, int, int], device: torch.device
) -> torch.Tensor:
    """
    Per channel residual std: spatial table if the spatial size changes, temporal table otherwise.

    returns:
        scale: [1, C, 1, 1, 1], dtype: torch.float32
    """
    spatial = tuple(target_size[1:]) != tuple(source_shape[3:])
    table = RESIDUAL_STD_SPATIAL if spatial else RESIDUAL_STD_TEMPORAL
    return torch.tensor(table, device=device, dtype=torch.float32)[None, :, None, None, None]


def from_residual(residual: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
    """
    args:
        residual: [B, C, T_hr, H_hr, W_hr]
        latents_source: [B, C, T_lr, H_lr, W_lr], normalized
    returns:
        latents_target: [B, C, T_hr, H_hr, W_hr], normalized, dtype: torch.float32
    """
    target_size = tuple(residual.shape[2:])
    base = align_source(latents_source.float(), target_size)
    return base + residual_scale(latents_source.shape, target_size, residual.device) * residual.float()


def conv_rows(conv: nn.Conv2d, features: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """
    Output rows [start, end) of a 3x3 convolution with padding 1 (exact, reads one halo row on each side).

    args:
        features: [N, C, H, W]
    returns:
        output: [N, C_out, end - start, W]
    """
    height = features.shape[2]
    rows = features[:, :, max(0, start - 1) : min(height, end + 1)]
    rows = functional.pad(rows, (0, 0, int(start == 0), int(end == height)))
    return functional.conv2d(rows, conv.weight, conv.bias, padding=(0, 1))


def make_group_norm(channels: int) -> nn.GroupNorm:
    groups = min(MAX_NORM_GROUPS, channels)
    while channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6)


def sinusoidal_embedding(values: torch.Tensor, scale: float) -> torch.Tensor:
    """
    args:
        values: [N]
    returns:
        embedding: [N, FREQUENCY_DIM], dtype: torch.float32
    """
    half_dim = FREQUENCY_DIM // 2
    frequencies = torch.exp(
        -math.log(10000.0) * torch.arange(half_dim, device=values.device, dtype=torch.float32) / half_dim
    )
    angles = values.float()[:, None] * scale * frequencies[None, :]  # [N, half_dim]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def make_projection(condition_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(FREQUENCY_DIM, condition_dim), nn.SiLU(), nn.Linear(condition_dim, condition_dim)
    )


class ConditioningEncoder(nn.Module):
    """
    RMS normalized sum of MLP embeddings of the noise level, the high frequency feature (or its learned null
    embedding) and, for single step students, the distilled guidance scale.
    """

    def __init__(self, condition_dim: int, guided: bool) -> None:
        super().__init__()
        self.sigma_projection = make_projection(condition_dim)
        self.hff_projection = make_projection(condition_dim)
        self.null_hff = nn.Parameter(torch.zeros(condition_dim))
        if guided:
            self.guidance_projection = make_projection(condition_dim)

    def forward(
        self,
        sigmas: torch.Tensor,
        hff: torch.Tensor,
        hff_mask: torch.Tensor,
        guidance: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        args:
            sigmas: [B], values: [0...1], 1 is pure noise
            hff: [B], values: [0...1]
            hff_mask: [B], dtype: torch.bool, False = null hff embedding
            guidance: [B], >= 1, only for guided (single step) models
        returns:
            condition: [B, condition_dim]
        """
        weight_dtype = self.sigma_projection[0].weight.dtype
        sigma_embedding = self.sigma_projection(sinusoidal_embedding(sigmas, SIGMA_SCALE).to(weight_dtype))
        hff_embedding = self.hff_projection(sinusoidal_embedding(hff, HFF_SCALE).to(weight_dtype))
        hff_embedding = torch.where(
            hff_mask[:, None], hff_embedding, self.null_hff.to(hff_embedding.dtype)[None]
        )
        condition = sigma_embedding + hff_embedding
        if hasattr(self, "guidance_projection"):
            assert guidance is not None, "single step models need a guidance value"
            guidance_embedding = self.guidance_projection(
                sinusoidal_embedding(guidance - 1.0, GUIDANCE_SCALE).to(weight_dtype)
            )
            condition = condition + guidance_embedding
        return functional.rms_norm(condition, (condition.shape[-1],))


class PlainResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm_first = make_group_norm(channels)
        self.conv_first = nn.Conv2d(channels, channels, 3, padding=1)
        self.norm_second = make_group_norm(channels)
        self.conv_second = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = self.conv_first(functional.silu(self.norm_first(features)))
        return features + self.conv_second(functional.silu(self.norm_second(hidden)))


class SourceEncoder(nn.Module):
    """
    Learned upsampling of the source latents: residual blocks at the source resolution, pixel shuffle 2x spatial
    upsampling, causal phase temporal upsampling, projection to the transformer width.
    """

    def __init__(self, channels: int, output_channels: int, num_blocks: int) -> None:
        super().__init__()
        self.input_conv = nn.Conv2d(LATENT_CHANNELS, channels, 3, padding=1)
        self.blocks = nn.Sequential(*(PlainResidualBlock(channels) for _ in range(num_blocks)))
        self.spatial_norm = make_group_norm(channels)
        self.spatial_upsample = nn.Conv2d(channels, 4 * channels, 3, padding=1)
        self.temporal_phases = nn.Conv2d(2 * channels, 2 * channels, 1)
        self.output = nn.Conv2d(channels, output_channels, 1)

    def forward(self, latents_source: torch.Tensor, target_size: tuple[int, int, int]) -> torch.Tensor:
        """
        args:
            latents_source: [B, C, T_lr, H_lr, W_lr]
            target_size: (T_hr, H_hr, W_hr)
        returns:
            features: [B * T_hr, output_channels, H_hr, W_hr]
        """
        spatial = tuple(target_size[1:]) != tuple(latents_source.shape[3:])
        if spatial:
            assert tuple(target_size[1:]) == (2 * latents_source.shape[3], 2 * latents_source.shape[4])
        encoded = self.encode(latents_source, spatial)
        return self.upsample_rows(encoded, latents_source.shape[0], target_size[0], spatial, 0, target_size[1])

    def encode(self, latents_source: torch.Tensor, spatial: bool) -> torch.Tensor:
        """
        Source resolution part (group norms need whole frames).

        args:
            latents_source: [B, C, T_lr, H_lr, W_lr]
        returns:
            encoded: [B * T_lr, channels, H_lr, W_lr], input of `upsample_rows`
        """
        batch_size, _, source_frames, source_height, source_width = latents_source.shape
        folded = latents_source.permute(0, 2, 1, 3, 4).reshape(
            batch_size * source_frames, LATENT_CHANNELS, source_height, source_width
        )
        features = self.blocks(self.input_conv(folded))  # [B * T_lr, D, h, w]
        return functional.silu(self.spatial_norm(features)) if spatial else features

    def upsample_rows(
        self, encoded: torch.Tensor, batch_size: int, target_frames: int, spatial: bool, start: int, end: int
    ) -> torch.Tensor:
        """
        args:
            encoded: [B * T_lr, channels, H_lr, W_lr], output of `encode`
            start, end: target rows, even with spatial upsampling
        returns:
            features: [B * T_hr, output_channels, end - start, W_hr], rows [start, end) of `forward`
        """
        if spatial:
            features = functional.pixel_shuffle(conv_rows(self.spatial_upsample, encoded, start // 2, end // 2), 2)
        else:
            features = encoded[:, :, start:end]
        source_frames = features.shape[0] // batch_size
        channels, target_height, target_width = features.shape[1:]
        if target_frames != source_frames:
            assert target_frames - 1 == 2 * (source_frames - 1)
            features = features.reshape(batch_size, source_frames, channels, target_height, target_width)
            previous = torch.cat([features[:, :1], features[:, :-1]], dim=1)
            pair = torch.cat([features, previous], dim=2).reshape(
                batch_size * source_frames, 2 * channels, target_height, target_width
            )
            phases = self.temporal_phases(pair).reshape(
                batch_size, source_frames, 2, channels, target_height, target_width
            )
            odd = features[:, 1:] + phases[:, 1:, 0]  # target frames 2k - 1
            even = features[:, 1:] + phases[:, 1:, 1]  # target frames 2k
            rest = torch.stack([odd, even], dim=2).reshape(
                batch_size, 2 * (source_frames - 1), channels, target_height, target_width
            )
            features = torch.cat([features[:, :1], rest], dim=1).reshape(
                batch_size * target_frames, channels, target_height, target_width
            )
        return self.output(features)


def window_partition(tokens: torch.Tensor) -> torch.Tensor:
    """
    args:
        tokens: [N, H, W, D]
    returns:
        windows: [N, windows, WINDOW_SIZE * WINDOW_SIZE, D]
    """
    count, height, width, dim = tokens.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    tokens = tokens.reshape(count, rows, WINDOW_SIZE, columns, WINDOW_SIZE, dim).permute(0, 1, 3, 2, 4, 5)
    return tokens.reshape(count, rows * columns, WINDOW_SIZE * WINDOW_SIZE, dim)


def window_merge(windows: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """
    args:
        windows: [N, windows, WINDOW_SIZE * WINDOW_SIZE, D]
    returns:
        tokens: [N, H, W, D]
    """
    count, _, _, dim = windows.shape
    rows, columns = height // WINDOW_SIZE, width // WINDOW_SIZE
    windows = windows.reshape(count, rows, columns, WINDOW_SIZE, WINDOW_SIZE, dim).permute(0, 1, 3, 2, 4, 5)
    return windows.reshape(count, height, width, dim)


def shifted_window_mask(height: int, width: int, shift: int, device: torch.device) -> torch.Tensor:
    """
    Swin mask for cyclically shifted windows: tokens attend only within their original region.

    returns:
        mask: [windows, WINDOW_SIZE ** 2, WINDOW_SIZE ** 2], dtype: torch.bool, True = attend
    """
    region = torch.zeros(height, width, device=device)
    label = 0
    for row_slice in (slice(0, -WINDOW_SIZE), slice(-WINDOW_SIZE, -shift), slice(-shift, None)):
        for column_slice in (slice(0, -WINDOW_SIZE), slice(-WINDOW_SIZE, -shift), slice(-shift, None)):
            region[row_slice, column_slice] = label
            label += 1
    region_windows = window_partition(region[None, :, :, None])[0, :, :, 0]  # [windows, window tokens]
    return region_windows[:, :, None] == region_windows[:, None, :]


def rows_per_band(count: int, height: int, width: int) -> int:
    """
    returns:
        rows per band, a multiple of WINDOW_SIZE, such that a band of `count` frames has about TOKENS_PER_CHUNK
        tokens (at least one window row)
    """
    window_rows = max(1, TOKENS_PER_CHUNK // (count * width * WINDOW_SIZE))
    return min(height, window_rows * WINDOW_SIZE)


class TransformerBlock(nn.Module):
    """
    DiT style block with adaLN-zero modulation: (shifted) window self-attention, causal gated depthwise temporal
    convolution (skipped for single frames), GELU MLP with a depthwise 3x3 convolution.
    """

    def __init__(self, config: WanTransformerConfig, shift: bool) -> None:
        super().__init__()
        dim = config.width
        self.head_dim = config.head_dim
        self.heads = dim // config.head_dim
        self.shift = WINDOW_SIZE // 2 if shift else 0
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 9 * dim))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.spatial_qkv = nn.Linear(dim, 3 * dim)
        self.spatial_output = nn.Linear(dim, dim)
        self.query_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        self.key_norm = nn.RMSNorm(config.head_dim, eps=1e-6)
        self.relative_bias = nn.Parameter(torch.zeros(self.heads, (2 * WINDOW_SIZE - 1) ** 2))
        coordinates = torch.stack(
            torch.meshgrid(torch.arange(WINDOW_SIZE), torch.arange(WINDOW_SIZE), indexing="ij")
        ).flatten(1)  # [2, window tokens]
        relative = coordinates[:, :, None] - coordinates[:, None, :] + WINDOW_SIZE - 1
        self.register_buffer(
            "relative_index", relative[0] * (2 * WINDOW_SIZE - 1) + relative[1], persistent=False
        )
        self.temporal_input = nn.Linear(dim, 2 * dim)
        self.temporal_weight = nn.Parameter(torch.zeros(TEMPORAL_KERNEL, dim))
        self.temporal_output = nn.Linear(dim, dim)
        self.feed_forward_input = nn.Linear(dim, config.mlp_hidden)
        self.feed_forward_conv = nn.Conv2d(
            config.mlp_hidden, config.mlp_hidden, 3, padding=1, groups=config.mlp_hidden
        )
        self.feed_forward_output = nn.Linear(config.mlp_hidden, dim)

    def _spatial_attention(self, tokens: torch.Tensor, shift_mask: torch.Tensor | None) -> torch.Tensor:
        """
        args:
            tokens: [N, h, W, D], whole window rows, already cyclically shifted for shifted blocks
            shift_mask: [windows, t, t] of these window rows, dtype: torch.bool, None for unshifted blocks
        returns:
            attended: [N, h, W, D]
        """
        count, height, width, dim = tokens.shape
        windows = window_partition(self.spatial_qkv(tokens))  # [N, windows, t, 3D]
        num_windows, window_tokens = windows.shape[1], windows.shape[2]
        qkv = windows.reshape(count * num_windows, window_tokens, 3, self.heads, self.head_dim).permute(
            2, 0, 3, 1, 4
        )
        del windows
        qkv = torch.stack([self.query_norm(qkv[0]), self.key_norm(qkv[1]), qkv[2]])
        bias = self.relative_bias[:, self.relative_index].to(qkv.dtype)[None]  # [1, heads, t, t]
        if shift_mask is not None:
            bias = bias.masked_fill(~shift_mask[:, None], float("-inf"))  # [windows, heads, t, t]
            bias = bias.expand(count, -1, -1, -1, -1).reshape(
                count * num_windows, self.heads, window_tokens, window_tokens
            )
        attended = functional.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=bias)
        del qkv
        attended = attended.permute(0, 2, 1, 3).reshape(count, num_windows, window_tokens, dim)
        return window_merge(self.spatial_output(attended), height, width)

    def _temporal_mixing(
        self, tokens: torch.Tensor, num_frames: int, previous: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Causal gated depthwise temporal convolution: out_t = W_o (silu(g_t) * sum_k w_k * v_{t - k}).

        args:
            tokens: [B * T, h, W, D]
            previous: [B, k - 1, h, W, D], values v of the frames before the first one, None = zeros (clip start)
        returns:
            mixed: [B * T, h, W, D]
            previous: [B, k - 1, h, W, D], values v of the last frames, for the next frames
        """
        count, height, width, dim = tokens.shape
        batch_size = count // num_frames
        gate, value = (
            self.temporal_input(tokens).reshape(batch_size, num_frames, height, width, 2 * dim).chunk(2, dim=-1)
        )
        if previous is None:
            previous = value.new_zeros(batch_size, TEMPORAL_KERNEL - 1, height, width, dim)
        padded = torch.cat([previous, value], dim=1)  # [B, T + k - 1, h, W, D]
        del value
        mixed = sum(
            self.temporal_weight[offset]
            * padded[:, TEMPORAL_KERNEL - 1 - offset : TEMPORAL_KERNEL - 1 - offset + num_frames]
            for offset in range(TEMPORAL_KERNEL)
        )
        previous = padded[:, padded.shape[1] - (TEMPORAL_KERNEL - 1) :].clone()
        del padded
        mixed = (functional.silu(gate) * mixed).reshape(count, height, width, dim)
        return self.temporal_output(mixed), previous

    def _feed_forward(self, tokens: torch.Tensor, crop: tuple[int, int] = (0, 0)) -> torch.Tensor:
        """
        args:
            tokens: [N, h, W, D], including `crop` = (top, bottom) halo rows for the 3x3 convolution
        returns:
            output: [N, h - top - bottom, W, D]
        """
        hidden = self.feed_forward_input(tokens).permute(0, 3, 1, 2)  # [N, F, h, W]
        hidden = self.feed_forward_conv(hidden)
        hidden = hidden[:, :, crop[0] : hidden.shape[2] - crop[1]].permute(0, 2, 3, 1)
        return self.feed_forward_output(functional.gelu(hidden, approximate="tanh"))

    def forward(
        self,
        tokens: torch.Tensor,
        condition: torch.Tensor,
        num_frames: int,
        shift_mask: torch.Tensor | None,
        temporal: bool,
        previous: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Updates the tokens in place, chunk by chunk: spatial attention and feed forward in chunks of frames and
        bands of rows (exact: attention bands are whole window rows, feed forward bands read one halo row on each
        side for the depthwise convolution), the temporal convolution in chunks of rows. A clip can also be fed in
        consecutive chunks of frames (exact, the temporal convolution is causal): `previous` carries the temporal
        state from one chunk to the next.

        args:
            tokens: [B * T, H, W, D], T frames of the clip
            condition: [B * T, condition_dim]
            num_frames: T
            shift_mask: [windows, t, t], dtype: torch.bool
            temporal: the clip has more than one frame (single frames skip the temporal convolution)
            previous: [B, k - 1, H, W, D], temporal state after the previous chunk, None at the clip start
        returns:
            tokens: [B * T, H, W, D]
            previous: [B, k - 1, H, W, D] temporal state for the next chunk, None if not temporal
        """
        count, height, width, _ = tokens.shape
        modulation = self.modulation(condition)[:, None, None, :].chunk(9, dim=-1)  # 9 x [N, 1, 1, D]
        shift_a, scale_a, gate_a, shift_t, scale_t, gate_t, shift_f, scale_f, gate_f = modulation
        frames_per_chunk = max(1, TOKENS_PER_CHUNK // (height * width))
        band_rows = rows_per_band(min(count, frames_per_chunk), height, width)
        columns = width // WINDOW_SIZE
        for first in range(0, count, frames_per_chunk):
            part = slice(first, first + frames_per_chunk)
            frames = tokens[part]
            for start in range(0, height, band_rows):
                end = min(height, start + band_rows)
                if self.shift:
                    rows = (torch.arange(start, end, device=tokens.device) + self.shift) % height
                    band = torch.roll(frames.index_select(1, rows), -self.shift, dims=2)
                    mask = shift_mask[start // WINDOW_SIZE * columns : end // WINDOW_SIZE * columns]
                    attended = self._spatial_attention(self.norm(band) * (1 + scale_a[part]) + shift_a[part], mask)
                    frames.index_add_(1, rows, gate_a[part] * torch.roll(attended, self.shift, dims=2))
                else:
                    band = frames[:, start:end]
                    band += gate_a[part] * self._spatial_attention(
                        self.norm(band) * (1 + scale_a[part]) + shift_a[part], None
                    )
        next_previous = None
        if temporal:
            next_previous = tokens.new_empty(count // num_frames, TEMPORAL_KERNEL - 1, height, width, tokens.shape[3])
            rows_per_chunk = max(1, TOKENS_PER_CHUNK // (count * width))
            for start in range(0, height, rows_per_chunk):
                rows = slice(start, start + rows_per_chunk)
                modulated = self.norm(tokens[:, rows]) * (1 + scale_t) + shift_t
                mixed, next_previous[:, :, rows] = self._temporal_mixing(
                    modulated, num_frames, None if previous is None else previous[:, :, rows]
                )
                tokens[:, rows] += gate_t * mixed
                del mixed, modulated
        for first in range(0, count, frames_per_chunk):
            part = slice(first, first + frames_per_chunk)
            frames = tokens[part]
            previous_row = None  # last row of the previous band before its update (top halo)
            for start in range(0, height, band_rows):
                end = min(height, start + band_rows)
                halo_end = min(height, end + 1)
                band = frames[:, start:halo_end]
                if previous_row is not None:
                    band = torch.cat([previous_row, band], dim=1)
                crop = (int(previous_row is not None), halo_end - end)
                output = self._feed_forward(self.norm(band) * (1 + scale_f[part]) + shift_f[part], crop)
                del band
                previous_row = frames[:, end - 1 : end].clone() if end < height else None
                frames[:, start:end] += gate_f[part] * output
                del output
        return tokens, next_previous


class SteppeWanTransformer(nn.Module):
    """
    Velocity model of the residual flow on normalized Wan 2.1 latents. `guided` adds the distilled guidance
    condition of the single step students.
    """

    supports_temporal = True

    def __init__(self, config: WanTransformerConfig, guided: bool) -> None:
        super().__init__()
        dim = config.width
        self.config = config
        self.guided = guided
        self.conditioning = ConditioningEncoder(config.condition_dim, guided)
        self.frame_projection = nn.Sequential(nn.Linear(FREQUENCY_DIM, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.input_conv = nn.Conv2d(2 * LATENT_CHANNELS, dim, 3, padding=1)
        self.source_encoder = SourceEncoder(config.source_encoder_width, dim, config.source_encoder_blocks)
        self.blocks = nn.ModuleList(
            TransformerBlock(config, shift=index % 2 == 1) for index in range(config.depth)
        )
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(config.condition_dim, 2 * dim))
        self.output_norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.output = nn.Linear(dim, LATENT_CHANNELS)

    @property
    def dtype(self) -> torch.dtype:
        return self.input_conv.weight.dtype

    def activation_bytes(self, num_frames: int, height: int, width: int, temporal: bool) -> int:
        """
        returns:
            rough peak activation memory in bytes of upscaling one sample to a [T, H, W] target latent grid: the
            residual stream of one chunk of frames, the temporal state of every block, the activations of one band
            of rows and float32 latents of the sampler
        """
        element_size = torch.finfo(self.dtype).bits // 8
        frame_tokens = height * width
        target_per_source = 2 if temporal else 1
        chunk_frames = max(1, STREAM_TOKENS_PER_CHUNK // (frame_tokens * target_per_source)) * target_per_source
        stream_tokens = min(num_frames, chunk_frames) * frame_tokens
        state_tokens = len(self.blocks) * (TEMPORAL_KERNEL - 1) * frame_tokens if num_frames > 1 else 0
        band = BAND_ACTIVATION_FACTOR * min(stream_tokens, TOKENS_PER_CHUNK) * self.config.mlp_hidden
        sampler_bytes = SAMPLER_BYTES_PER_VALUE_SINGLE_STEP if self.guided else SAMPLER_BYTES_PER_VALUE_FLOW
        sampler = sampler_bytes * num_frames * frame_tokens * LATENT_CHANNELS
        return element_size * ((stream_tokens + state_tokens) * self.config.width + band) + sampler

    def from_residual(self, residual: torch.Tensor, latents_source: torch.Tensor) -> torch.Tensor:
        """
        args:
            residual: [B, C, T_hr, H_hr, W_hr]
            latents_source: [B, C, T_lr, H_lr, W_lr], normalized
        returns:
            latents_target: [B, C, T_hr, H_hr, W_hr], normalized, dtype: torch.float32
        """
        return from_residual(residual, latents_source)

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
            noisy_residual: [B, C, T, H, W], H and W multiples of WINDOW_SIZE
            sigmas: [B], values: [0...1], 1 is pure noise
            latents_source: [B, C, T_lr, H_lr, W_lr], normalized Wan 2.1 latents
            hff: [B], values: [0...1]
            hff_mask: [B], dtype: torch.bool, False = null hff embedding
            guidance: [B], >= 1, only for guided (single step) models
        returns:
            velocity: [B, C, T, H, W] (noise - residual), dtype: model dtype
        """
        condition = self.conditioning(sigmas, hff, hff_mask, guidance)  # [B, D_c]
        batch_size, channels, num_frames, height, width = noisy_residual.shape
        source_frames = latents_source.shape[2]
        temporal = num_frames != source_frames
        spatial = (height, width) != tuple(latents_source.shape[3:])
        if spatial:
            assert (height, width) == (2 * latents_source.shape[3], 2 * latents_source.shape[4])
        latents_source = latents_source.to(noisy_residual.dtype)
        shift_mask = shifted_window_mask(height, width, WINDOW_SIZE // 2, noisy_residual.device)
        velocity = noisy_residual.new_empty(batch_size, num_frames, height, width, channels)
        previous = [None] * len(self.blocks)
        target_per_source = 2 if temporal else 1
        chunk = max(1, STREAM_TOKENS_PER_CHUNK // (batch_size * height * width * target_per_source))
        for first in range(0, source_frames, chunk):
            last = min(source_frames, first + chunk)
            # target frames of source frames [first, last): target frame j <- source frame ceil(j / 2)
            target_first = max(0, 2 * first - 1) if temporal else first
            target_last = 2 * last - 1 if temporal else last
            count = target_last - target_first
            tokens = self._embed(
                noisy_residual[:, :, target_first:target_last], latents_source, first, last, target_first, spatial, temporal
            )
            chunk_condition = condition.repeat_interleave(count, dim=0)  # [B * T_chunk, D_c]
            for index, block in enumerate(self.blocks):
                tokens, previous[index] = block(
                    tokens, chunk_condition, count, shift_mask, num_frames > 1, previous[index]
                )
            velocity[:, target_first:target_last] = self._project(tokens, chunk_condition).reshape(
                batch_size, count, height, width, channels
            )
            del tokens
        return velocity.permute(0, 4, 1, 2, 3)

    def _embed(
        self,
        noisy_residual: torch.Tensor,
        latents_source: torch.Tensor,
        first: int,
        last: int,
        target_first: int,
        spatial: bool,
        temporal: bool,
    ) -> torch.Tensor:
        """
        Input tokens of the target frames of source frames [first, last), in bands of rows. With temporal upsampling
        the source frame before `first` is encoded again (its features feed the temporal phases) and dropped.

        args:
            noisy_residual: [B, C, T_chunk, H, W], the target frames of the chunk
            latents_source: [B, C, T_lr, H_lr, W_lr], the whole clip
            target_first: index of the first target frame of the chunk in the clip
        returns:
            tokens: [B * T_chunk, H, W, D]
        """
        batch_size, channels, count, height, width = noisy_residual.shape
        source_first = max(0, first - 1) if temporal else first
        source = latents_source[:, :, source_first:last]
        extra = first - source_first  # leading target frames to drop (0 or 1)
        source_targets = count + extra
        aligned = align_source(source, (source_targets, height, width))[:, :, extra:]
        stacked = torch.cat([noisy_residual, aligned], dim=1)
        folded = stacked.permute(0, 2, 1, 3, 4).reshape(batch_size * count, 2 * channels, height, width)
        del aligned, stacked
        encoded = self.source_encoder.encode(source, spatial)
        frame_indices = torch.arange(target_first, target_first + count, device=folded.device).repeat(batch_size)
        frame_embedding = self.frame_projection(sinusoidal_embedding(frame_indices, 1.0).to(folded.dtype))
        tokens = folded.new_empty(batch_size * count, height, width, self.config.width)
        band_rows = rows_per_band(batch_size * count, height, width)
        for start in range(0, height, band_rows):
            end = min(height, start + band_rows)
            features = conv_rows(self.input_conv, folded, start, end)  # [B * T_chunk, D, rows, W]
            upsampled = self.source_encoder.upsample_rows(encoded, batch_size, source_targets, spatial, start, end)
            upsampled = upsampled.reshape(batch_size, source_targets, *upsampled.shape[1:])[:, extra:]
            features += upsampled.reshape(batch_size * count, *upsampled.shape[2:])
            del upsampled
            tokens[:, start:end] = features.permute(0, 2, 3, 1) + frame_embedding[:, None, None, :]
        return tokens

    def _project(self, tokens: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        """
        Modulated output projection in chunks of frames and bands of rows.

        args:
            tokens: [N, H, W, D]
            condition: [N, D_c]
        returns:
            velocity: [N, H, W, C]
        """
        count, height, width, _ = tokens.shape
        shift, scale = self.output_modulation(condition)[:, None, None, :].chunk(2, dim=-1)
        velocity = tokens.new_empty(count, height, width, LATENT_CHANNELS)
        frames_per_chunk = max(1, TOKENS_PER_CHUNK // (height * width))
        band_rows = rows_per_band(min(count, frames_per_chunk), height, width)
        for first in range(0, count, frames_per_chunk):
            part = slice(first, first + frames_per_chunk)
            for start in range(0, height, band_rows):
                rows = slice(start, start + band_rows)
                modulated = self.output_norm(tokens[part, rows]) * (1 + scale[part]) + shift[part]
                velocity[part, rows] = self.output(modulated)
        return velocity

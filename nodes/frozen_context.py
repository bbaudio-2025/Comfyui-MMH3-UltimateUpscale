"""Frozen-context seam between time chunks (opt-in: `context_frames` on 'MMH3 Temporal Split Params').

The default seam re-samples an overlap in BOTH neighbouring chunks and cross-fades the two results. Two independent
re-draws of a moving face are two slightly different drawings, and the cross-fade shows both at once (a doubled
contour) for the length of the overlap.

With a frozen context the next chunk does not re-draw the overlap at all: the previous chunk's last `context_frames`
frames (its RESULT, already at the upscaled size) are written into the head of the next chunk's latent and frozen by
the noise mask (0 = keep), so the model sees them as fixed context and continues them. Only the frames after the
context are appended; nothing is cross-faded. This is the same idea as Easy-Media's H3 "HiRes continuity" second pass.

The grid matters. The H3 video VAE encodes every 17 frames on their own (latents 1,4,4,4,4 frames), and the model
reads a latent's frame span from its index INSIDE the sampled window. A window that does not start on such a 17-frame
cycle (latent index % 5 != 0) is drawn with single-frame latents where the decoder expects four-frame ones, which
shows up as artefacts every 17 frames. So every window starts on a cycle: a chunk ends at latent % 5 == context % 5
and the next window starts `context` latents earlier. The context lengths that allow this are whole cycles + 5
frames: 5, 22, 39, 56 frames (2, 7, 12, 17 latents) — 22 is the common choice. With 22, every window is a native H3
clip length (17n + 5 frames).

Pure torch, no ComfyUI imports, so it can be tested on CPU (tests/test_frozen_context.py).
"""
import torch

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
CYCLE = len(FRAME_PER_TOKEN)                 # latents per 17-frame VAE cycle
CONTEXT_FRAMES = (5, 22, 39, 56)             # whole cycles + 5 frames: the next window starts on a cycle


def frames_for_tokens(n):
    """Pixel frames covered by the first `n` video latents."""
    return sum(FRAME_PER_TOKEN[i % CYCLE] for i in range(int(n)))


def tokens_for_frames(f):
    """Smallest latent count whose frames reach at least `f`."""
    n, acc = 0, 0
    while acc < f:
        acc += FRAME_PER_TOKEN[n % CYCLE]
        n += 1
    return n


def context_steps(context_frames):
    """Latents of a frozen context of `context_frames` frames; ValueError when it is not one of CONTEXT_FRAMES."""
    context_frames = int(context_frames)
    if context_frames not in CONTEXT_FRAMES:
        raise ValueError(f"context_frames must be one of {CONTEXT_FRAMES} (whole 17-frame cycles + 5), "
                         f"got {context_frames}")
    return tokens_for_frames(context_frames)


def compute_context_segments(tv, chunk_length, context_frames, lead=False):
    """Windows for the frozen-context seam: [(k0, f0, k1, f1, new_k)].

    [k0, k1) is the window that is sampled (latents), f0/f1 its pixel frames; new_k is where its new latents start
    (k0 for the first window, k0 + context for every later one, i.e. the previous window's end). Every window starts
    on a VAE cycle; the window length is the cycle-aligned length nearest to `chunk_length` frames; a remainder
    shorter than one cycle is folded into the last window.

    lead: the latent starts with `context_frames` placeholder frames for an outside context (`context_latent`, the
    previous clip's tail), so the first window is a continuation as well: its new latents start after the context."""
    ctx = context_steps(context_frames)
    tv = int(tv)
    if lead and tv <= ctx:
        raise ValueError(f"with a context_latent the latent must start with {context_frames} placeholder frames and "
                         f"go on after them; it has {frames_for_tokens(tv)} frames")
    phase = ctx % CYCLE
    want = tokens_for_frames(int(chunk_length))
    cands = [n for n in range(ctx + CYCLE, max(want, ctx + CYCLE) + CYCLE + 1) if n % CYCLE == phase]
    win = min(cands, key=lambda n: (abs(n - want), n))
    step = win - ctx
    k1 = min(win, tv)
    if tv - k1 < CYCLE:
        k1 = tv
    out = [(0, 0, k1, frames_for_tokens(k1), ctx if lead else 0)]
    while k1 < tv:
        k0 = k1 - ctx
        end = min(k1 + step, tv)
        if tv - end < CYCLE:
            end = tv
        out.append((k0, frames_for_tokens(k0), end, frames_for_tokens(end), k1))
        k1 = end
    return out


def lead_context(context_latent, video, context_frames):
    """The outside context for the first window: the last `context_frames` frames of `context_latent` (a LATENT dict
    holding a video latent [1, C, T, H, W] or an AV latent whose first tensor is the video), as latents.

    It must be the previous clip's result at the size the chunks are sampled at, encoded on its own (22 frames = a
    native 7-latent clip), so its tail starts on a VAE cycle - the same thing the seam plants between chunks."""
    s = context_latent["samples"] if isinstance(context_latent, dict) else context_latent
    if hasattr(s, "tensors"):
        s = s.tensors[0]
    if not torch.is_tensor(s) or s.dim() != 5 or s.shape[0] != 1:
        raise ValueError("context_latent must be one H3 video latent [1, C, T, H, W] (or an AV latent)")
    if s.shape[1] != video.shape[1]:
        raise ValueError(f"context_latent has {s.shape[1]} channels, the latent {video.shape[1]}")
    ctx = context_steps(context_frames)
    if s.shape[2] < ctx or (s.shape[2] - ctx) % CYCLE:
        raise ValueError(f"context_latent has {s.shape[2]} latents: its last {context_frames} frames ({ctx} latents) "
                         f"must start on a VAE cycle - encode 17n + 5 frames, e.g. exactly the previous clip's last "
                         f"{context_frames}")
    return s[:, :, -ctx:]


def keep_profile(t, frozen, device=None):
    """[t] float mask along time: 0 for the first `frozen` latents (kept exactly as planted), 1 after."""
    p = torch.ones(int(t), dtype=torch.float32, device=device)
    p[:int(frozen)] = 0.0
    return p


def whole_chunk_masks(ta, keep=None, device=None, dtype=torch.float32):
    """(video_mask, audio_mask) for a chunk sampled whole (no spatial split).

    The audio is kept as is (mask 0), exactly like in every tile of the spatial path: without a mask the sampler
    noises the audio stream with the video and re-generates it, and the video is then drawn against re-generated
    audio (the node outputs the input audio either way, so this only shows as weaker lip-sync). The video mask is
    the frozen-context time profile `keep` ([T]) or 1 everywhere."""
    if keep is None:
        video = torch.ones((1, 1, 1, 1, 1), dtype=torch.float32, device=device)
    else:
        video = keep.to(device=device, dtype=torch.float32).view(1, 1, -1, 1, 1)
    audio = torch.zeros((1, 32, 2, int(ta)), dtype=dtype, device=device)
    return video, audio


def apply_keep_to_packed(flat_video, profile, channels, frame_size):
    """Multiply the video part of a PACKED denoise mask ([B, C*T*H*W], channel-major) by a per-latent profile.

    ComfyUI hands a `denoise_mask_function` the packed mask; a function that rebuilds the video part from a spatial
    mask must apply the time profile again or the frozen context would be released."""
    per = profile.to(device=flat_video.device, dtype=flat_video.dtype).repeat(int(channels))
    return flat_video * per.repeat_interleave(int(frame_size)).unsqueeze(0)

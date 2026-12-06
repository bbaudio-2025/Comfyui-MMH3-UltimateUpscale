"""Tests for the frozen-context seam helpers (nodes/frozen_context.py). CPU only, no ComfyUI needed.

    python tests/test_frozen_context.py        (or: python -m pytest -q tests)
"""
import importlib.util
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "frozen_context", os.path.join(HERE, "..", "nodes", "frozen_context.py"))
fc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fc)


def test_frames_tokens_grid():
    assert [fc.frames_for_tokens(n) for n in (0, 1, 2, 5, 7, 47)] == [0, 1, 5, 17, 22, 158]
    assert fc.tokens_for_frames(22) == 7 and fc.tokens_for_frames(158) == 47


def test_segments_two_chunks():
    # 158 frames (47 latents), chunk 102: window 1 = frames 0..106, window 2 = frames 85..157,
    # the first 22 frames of window 2 (85..106) are the previous result, new frames start at 107
    seg = fc.compute_context_segments(47, 102, 22)
    assert seg == [(0, 0, 32, 107, 0), (25, 85, 47, 158, 32)], seg


def test_segments_every_window_starts_on_a_vae_cycle():
    for frames in (158, 175, 260, 721, 1000):
        tv = fc.tokens_for_frames(frames)
        for chunk in (68, 102, 136, 153):
            for ctx in fc.CONTEXT_FRAMES:
                steps = fc.tokens_for_frames(ctx)
                seg = fc.compute_context_segments(tv, chunk, ctx)
                assert seg[0][:2] == (0, 0) and seg[-1][2] == tv
                prev_end = None
                for k0, f0, k1, f1, kn in seg:
                    assert k0 % 5 == 0, (frames, chunk, ctx, seg)
                    assert f0 == fc.frames_for_tokens(k0) and f1 == fc.frames_for_tokens(k1)
                    if prev_end is not None:
                        assert kn == prev_end and kn - k0 == steps
                    assert k1 > kn
                    prev_end = k1


def test_rejects_lengths_off_the_grid():
    for bad in (0, 17, 21, 25, 34):
        try:
            fc.compute_context_segments(47, 102, bad)
        except ValueError:
            continue
        raise AssertionError(f"{bad} frames is not a whole-cycle context")


def test_keep_profile():
    p = fc.keep_profile(10, 7)
    assert p.tolist() == [0.0] * 7 + [1.0] * 3
    assert fc.keep_profile(4, 0).tolist() == [1.0] * 4


def test_profile_on_packed_mask_matches_5d():
    # ComfyUI hands denoise_mask_function the packed mask: [B, 1, C*T*H*W (+ audio)]
    b, c, t, h, w = 1, 24, 9, 3, 4
    m5 = torch.rand(b, c, t, h, w)
    profile = fc.keep_profile(t, 4)
    flat = m5.reshape(b, -1).clone()
    got = fc.apply_keep_to_packed(flat, profile, channels=c, frame_size=h * w)
    assert torch.equal(got.reshape(b, c, t, h, w), m5 * profile.view(1, 1, t, 1, 1))


def test_whole_chunk_masks_freeze_the_audio():
    # default seam: the video samples everywhere, the audio is kept (as in the tile path)
    mv, ma = fc.whole_chunk_masks(ta=263)
    assert mv.shape == (1, 1, 1, 1, 1) and float(mv.min()) == 1.0
    assert ma.shape == (1, 32, 2, 263) and float(ma.abs().max()) == 0.0
    # frozen context: the time profile on the video, the audio kept as well
    keep = fc.keep_profile(12, 7)
    mv, ma = fc.whole_chunk_masks(ta=40, keep=keep)
    assert mv.shape == (1, 1, 12, 1, 1) and mv.flatten().tolist() == keep.tolist()
    assert float(ma.abs().max()) == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)

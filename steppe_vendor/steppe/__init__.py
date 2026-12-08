"""
Steppe: generative latent upscalers. 2x spatial and / or 2x temporal upscaling of VAE latents with a small
generative model; the output is decoded directly by the VAE, no extra denoising pass of the base model.
Latent spaces: Wan 2.1 VAE (images and videos), FLUX.2 VAE (images) and MiniMax-H3 video VAE.
Latent translators turn the latents of one VAE into the latents of another (MiniMax-H3-Image -> FLUX.2).

    from steppe import UpscaleSettings, load_upscaler

    upscaler = load_upscaler("steppe_wan_2_1_200M_1step.safetensors")
    upscaler.model.to("cuda")
    upscaled = upscaler.upscale(raw_wan_latents, UpscaleSettings(spatial=True, hff=0.9, guidance=1.0))

    flux_upscaler = load_upscaler("steppe_flux_2_200M_1step.safetensors")  # packed, normalized FLUX.2 latents

    translator = load_translator("steppe_h3_to_flux_2_200M_1step.safetensors")
    translator.model.to("cuda")
    flux_latents = translator.translate(h3_latents, TranslateSettings())  # decode with a FLUX.2 VAE

    compile_network(upscaler.model)  # optional torch.compile, about 20% faster after a warm-up
"""

from .acceleration import compile_network
from .catalog import CATALOG, CatalogEntry
from .hff import estimate_hff
from .latent_spaces import LATENT_SPACES, LatentSpace
from .model import ModelInfo, SteppeUpscaler, load_upscaler, load_upscaler_file
from .sampling import UpscaleSettings
from .translation import SteppeTranslator, TranslateSettings, load_translator, load_translator_file

__version__ = "1.4.1"

__all__ = [
    "CATALOG",
    "LATENT_SPACES",
    "CatalogEntry",
    "LatentSpace",
    "ModelInfo",
    "SteppeTranslator",
    "SteppeUpscaler",
    "TranslateSettings",
    "UpscaleSettings",
    "compile_network",
    "estimate_hff",
    "load_translator",
    "load_translator_file",
    "load_upscaler",
    "load_upscaler_file",
]

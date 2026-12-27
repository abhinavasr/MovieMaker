"""One band job in its own process: the models load, play every take, and leave the card with it.

DiffSynth-Music (Apache-2.0; ACE-Step 1.5 XL SFT with a "vocals control" template) hears the whole
voice and plays the full arrangement round it in one go. It also sings the voice again, so its own
separator then takes the drums, bass and other instruments out, and the person's real voice is
mixed over those afterwards. Owner's blind tests, 2026-12-27: every take beat ACE-Step's
one-instrument-at-a-time "lego" method.

    python worker.py spec.json        (written by server.py)
"""
import json
import sys
import time

import soundfile as sf
import torch
from diffsynth.diffusion.template import TemplatePipeline
from diffsynth.pipelines.diffsynth_music import DiffSynthMusicPipeline, ModelConfig

M = "DiffSynth-Studio/DiffSynth-Music"
SR = 48000


def _place(dtype):
    """Weights wait in RAM and visit the card when needed, so 24 GB is never filled."""
    return dict(offload_dtype=dtype, offload_device="cpu", onload_dtype=dtype, onload_device="cpu",
                preparing_dtype=dtype, preparing_device="cuda", computation_dtype=dtype,
                computation_device="cuda")


def _in_pieces(encode, piece=60 * SR, spare=2 * SR, frame=1920):
    """The voice is read by the audio encoder, which in one go needs 17 GB for two minutes and
    more than the card for five. In pieces of a minute, each with 2 s of its neighbours that are
    thrown away again, it needs under 10 and there is no seam."""
    def run(x, **kw):
        n = x.shape[-1]
        if n <= piece + spare:
            return encode(x, **kw)
        out = []
        for a in range(0, n, piece):
            b = min(a + piece, n)
            lo, hi = max(0, a - spare), min(n, b + spare)
            z = encode(x[..., lo:hi], **kw)
            out.append(z[..., (a - lo) // frame:(a - lo) // frame + -(-(b - a) // frame)])
        return torch.cat(out, dim=-1)
    return run


def main(spec: dict) -> dict:
    half, full = _place(torch.bfloat16), _place(torch.float32)
    began = time.time()
    y, sr = sf.read(spec["voice"], dtype="float32", always_2d=True)
    if sr != SR or y.shape[1] != 2:
        raise ValueError("the voice must be 48 kHz stereo")
    voice = torch.from_numpy(y.T.copy())
    voice = voice[:, :voice.shape[1] // 3840 * 3840]           # whole latent frames
    pipe = DiffSynthMusicPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda",
        model_configs=[ModelConfig(model_id=M, origin_file_pattern=f"{p}/model.safetensors", **c)
                       for p, c in (("transformer", half), ("conditioner", half),
                                    ("text_encoder", half), ("vae", half),
                                    ("track_separator", full))],
        tokenizer_config=ModelConfig(model_id=M, origin_file_pattern="text_encoder/"),
        vram_limit=torch.cuda.mem_get_info("cuda")[1] / 2 ** 30 - 2)
    assert pipe.vae.upsampling_factor == 1920
    pipe.vae.encode = _in_pieces(pipe.vae.encode)
    control = TemplatePipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device="cuda", lazy_loading=True,
        model_configs=[ModelConfig(model_id=M, origin_file_pattern="template_control/")])
    loaded = time.time() - began
    takes = []
    for n, seed in enumerate(spec["seeds"]):
        t = time.time()
        hears = [{"model_id": 0, "audio": voice}]
        # bpm and key are always sent: left out, the pipeline silently assumes 100 and B minor.
        song = control(pipe, prompt=spec["prompt"], negative_prompt=pipe.default_negative_prompt,
                       lyrics="", duration=voice.shape[1] / SR, bpm=int(spec["bpm"]),
                       keyscale=spec["key"], seed=int(seed), tiled=True, cfg_scale=4,
                       num_inference_steps=50, template_inputs=hears,
                       negative_template_inputs=hears)
        band = pipe.extract_track(song, track=["drums", "bass", "other"])
        sf.write(f"{spec['out']}/{n}.flac", band.float().cpu().numpy().T.clip(-1, 1), SR)
        takes.append({"file": f"{n}.flac", "seed": int(seed), "took_s": round(time.time() - t, 1)})
        print("take", n, takes[-1], flush=True)
    return {"takes": takes, "load_s": round(loaded, 1), "seconds": round(voice.shape[1] / SR, 2),
            "peak_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    try:
        res = {"ok": True, "result": main(spec)}
    except Exception as exc:                                   # noqa: BLE001
        import traceback
        traceback.print_exc()
        text = f"{type(exc).__name__}: {exc}"
        res = {"ok": False, "error": text[:500], "oom": "out of memory" in text.lower()}
    json.dump(res, open(spec["result"], "w"))

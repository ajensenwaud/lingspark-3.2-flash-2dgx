"""Reference image and video inputs and tower outputs from the checkpoint's own code.

Run in the torch image with the FP8 source mounted at /model and an output dir at /out:
  python3 vision_ref.py /model /out
Writes pinned inputs (PNG frames, prompts), the processor's outputs (pixel patches, grids, token ids, 3D positions)
and the tower + linear_proj outputs, in bf16 (as served) and fp32.
"""
import json
import os
import sys
import types

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
sys.path.insert(0, src)
torch.manual_seed(0)


def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size=size)


def inputs():
    red = Image.new("RGB", (256, 256), (255, 0, 0))
    doc = Image.new("RGB", (700, 500), (255, 255, 255))
    d = ImageDraw.Draw(doc)
    lines = ["INVOICE 4471", "Date: 3 March 2026", "Item: 12 blue chairs", "Total: 1,284.50 EUR"]
    for i, t in enumerate(lines):
        d.text((40, 40 + i * 100), t, fill=(0, 0, 0), font=font(48))
    frames = []
    for i in range(8):
        f = Image.new("RGB", (256, 256), (255, 255, 255))
        x = 16 + i * 24
        ImageDraw.Draw(f).rectangle([x, 96, x + 64, 160], fill=(0, 0, 255))
        frames.append(f)
    red.save(f"{out}/red.png")
    doc.save(f"{out}/doc.png")
    for i, f in enumerate(frames):
        f.save(f"{out}/frame{i}.png")
    return red, doc, frames


def chat(kind, question):
    tag = "<|vision_start|><|image_pad|><|vision_end|>" if kind == "image" else "<|video_start|><|video_pad|><|video_end|>"
    return [{"role": "user", "content": [{"type": kind}, {"type": "text", "text": question}]}], tag


def tower():
    import importlib
    import importlib.abc
    import importlib.machinery
    import shutil

    class Anything:
        """A stand-in for any name: a decorator returns its function, a base class is object."""

        def __call__(self, *a, **k):
            return a[0] if len(a) == 1 and callable(a[0]) and not k else Anything()

        def __getattr__(self, attr):
            return Anything()

        def __mro_entries__(self, bases):
            return (object,)

    class Stubs(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        """The text model's kernel package (fla), absent here: the tower never calls it."""

        def find_spec(self, name, path=None, target=None):
            if name == "fla" or name.startswith("fla."):
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            m = types.ModuleType(spec.name)
            m.__path__ = []
            m.__getattr__ = lambda attr: Anything()
            return m

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, Stubs())
    pkg = "/tmp/lingref/lingref"
    os.makedirs(pkg, exist_ok=True)
    open(f"{pkg}/__init__.py", "w").close()
    for f in ("modeling_bailing_moe_v3_vl.py", "configuration_bailing_moe_v3_vl.py"):
        shutil.copy(f"{src}/{f}", pkg)
    sys.path.insert(0, "/tmp/lingref")
    M = importlib.import_module("lingref.modeling_bailing_moe_v3_vl")
    C = importlib.import_module("lingref.configuration_bailing_moe_v3_vl")
    cfg = C.BailingMoeV3VLConfig.from_pretrained(src)
    vis = M.BailingMoeV3VLVisionModel._from_config(cfg.vision_config).eval()
    wm = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
    want = {k: v for k, v in wm.items() if k.startswith("model.visual.") or k.startswith("linear_proj.")}
    sd_v, sd_p = {}, {}
    for shard in sorted(set(want.values())):
        with safe_open(f"{src}/{shard}", "pt") as f:
            for k in f.keys():
                if k in want:
                    t = f.get_tensor(k)
                    if k.startswith("model.visual."):
                        sd_v[k[len("model.visual."):]] = t
                    else:
                        sd_p[k[len("linear_proj."):]] = t
    print("linear_proj shapes", {k: tuple(v.shape) for k, v in sd_p.items()}, flush=True)
    vis.load_state_dict(sd_v, strict=True)
    (o1, i1), (o2, i2) = sd_p["0.weight"].shape, sd_p["2.weight"].shape  # 4608 -> 4096 -> 4096, as the checkpoint has it
    proj = torch.nn.Sequential(torch.nn.Linear(i1, o1), torch.nn.GELU(), torch.nn.Linear(i2, o2))
    proj.load_state_dict(sd_p, strict=True)
    return cfg, M, vis, proj


def run(vis, proj, px, grid, dtype):
    vis.to(dtype)
    proj.to(dtype)
    with torch.no_grad():
        h = vis(px.to(dtype), grid_thw=grid)
        return h.float().numpy(), proj(h).float().numpy()


def encode(proc, text, media):
    """The processor's __call__ for one prompt, minus its kwargs merge (which this transformers breaks)."""
    ip = proc.image_processor
    if "images" in media:
        enc = dict(ip(images=media["images"], videos=None, return_tensors="pt"))
        texts = proc._expand_image_tokens([text], enc["image_grid_thw"])
    else:
        frames, meta = media["videos"][0]
        enc = dict(ip(images=None, videos=[frames], do_resize=False, videos_timestamps_seconds=[meta["resmp_ts"]],
                      return_tensors="pt"))
        texts = proc._expand_video_tokens([text], enc)
    enc["input_ids"] = proc.tokenizer(texts, return_tensors="pt")["input_ids"]
    return enc


def main():
    from transformers import AutoProcessor

    for name in ("torchaudio", "cv2"):  # imported by the processor's audio and file readers; never called here
        try:
            __import__(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.__getattr__ = lambda attr: 0  # constants in default arguments
            sys.modules[name] = stub

    red, doc, frames = inputs()
    proc = AutoProcessor.from_pretrained(src, trust_remote_code=True)
    cfg, M, vis, proj = tower()
    fake = types.SimpleNamespace(_vl_config=cfg)
    fake.get_vision_position_ids = types.MethodType(M.BailingMoeV3VLModel.get_vision_position_ids, fake)
    video = torch.from_numpy(np.stack([np.asarray(f) for f in frames])).permute(0, 3, 1, 2).contiguous()
    ts = [i * 0.5 for i in range(8)]
    cases = [
        ("red", "image", "What colour is this image? Answer in one word.", {"images": [red]}),
        ("doc", "image", "What is the invoice total?", {"images": [doc]}),
        ("video", "video", "Which way does the blue square move?", {"videos": [(video, {"resmp_ts": ts})]}),
    ]
    manifest = {}
    for name, kind, q, media in cases:
        msgs, _ = chat(kind, q)
        text = proc.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = encode(proc, text, media)
        key = "pixel_values" if kind == "image" else "pixel_values_videos"
        gkey = "image_grid_thw" if kind == "image" else "video_grid_thw"
        px, grid = enc[key], enc[gkey]
        ids = enc["input_ids"]
        tt = enc.get("mm_token_type_ids")
        if tt is None:
            tt = torch.zeros_like(ids)
            tt[ids == cfg.image_token_id] = 1
            tt[ids == cfg.video_token_id] = 2
        pos, delta = M.BailingMoeV3VLModel.get_rope_index(
            fake, ids, torch.as_tensor(tt),
            image_grid_thw=grid if kind == "image" else None,
            video_grid_thw=grid.clone() if kind == "video" else None,
        )
        merged16, out16 = run(vis, proj, px, grid, torch.bfloat16)
        merged32, out32 = run(vis, proj, px, grid, torch.float32)
        np.save(f"{out}/{name}_pixels.npy", px.float().numpy())
        np.save(f"{out}/{name}_grid.npy", grid.numpy().astype(np.int32))
        np.save(f"{out}/{name}_ids.npy", ids[0].numpy().astype(np.int32))
        np.save(f"{out}/{name}_pos.npy", pos[:, 0].numpy().astype(np.int32))
        np.save(f"{out}/{name}_merged_bf16.npy", merged16)
        np.save(f"{out}/{name}_out_bf16.npy", out16)
        np.save(f"{out}/{name}_out_fp32.npy", out32)
        a, b = out16.ravel(), out32.ravel()
        cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
        manifest[name] = {
            "kind": kind, "question": q, "text": text, "expanded": proc.tokenizer.decode(ids[0]),
            "grid": grid.tolist(), "tokens": int(ids.shape[1]), "rope_delta": int(delta.item()),
            "pixels": list(px.shape), "out": list(out16.shape), "cos_bf16_fp32": cos,
        }
        print(name, grid.tolist(), tuple(px.shape), out16.shape, "bf16 vs fp32 cos", round(cos, 6), flush=True)
    manifest["video_timestamps"] = ts
    json.dump(manifest, open(f"{out}/manifest.json", "w"), indent=1)


main()

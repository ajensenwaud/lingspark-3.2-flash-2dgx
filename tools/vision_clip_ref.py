"""The checkpoint's own video path on clip.mp4: its fetch_video (v1, the default) and then the processor.

The first reference (vision_ref.py) handed the processor the eight PNG frames directly, skipping fetch_video, which
is the step that samples and sizes a clip. This runs that step on the clip itself, so the served path is compared
like with like. Run in a torch image with PyAV, the checkpoint's processor files at /ckpt and ref at /ref:
  python3 vision_clip_ref.py /ckpt /ref
It also prints fetch_video's sampling and sizing for a few clip shapes, the numbers the host test pins.
"""
import importlib
import json
import sys
import types

import numpy as np

src, ref = sys.argv[1], sys.argv[2]


def stub_cv2():
    # OpenCV is absent from the image. fetch_video only calls cv2.resize; the clip needs no resize, so a same-size
    # copy is exact and any real resize stops the run.
    cv2 = types.ModuleType("cv2")
    for k in ("INTER_CUBIC", "INTER_LINEAR", "INTER_NEAREST", "INTER_AREA", "INTER_LANCZOS4", "COLOR_RGB2GRAY"):
        setattr(cv2, k, 0)

    def resize(img, size, dst=None, interpolation=0):
        assert (img.shape[1], img.shape[0]) == tuple(size), f"a real resize {img.shape} -> {size}"
        dst[...] = img
        return dst

    cv2.resize = resize
    sys.modules["cv2"] = cv2
    sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))


def stub_read_video():
    # This torchvision has dropped io.read_video, the reader fetch_video falls back to. The stand-in is what it did
    # through PyAV: every frame as RGB, THWC, and the stream's average rate as video_fps.
    import av
    import torch
    import torchvision

    def read_video(path, output_format="THWC", start_pts=0.0, end_pts=None, pts_unit="sec"):
        with av.open(path) as c:
            s = c.streams.video[0]
            frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
            fps = float(s.average_rate)
        return torch.from_numpy(np.stack(frames)), torch.empty(0), {"video_fps": fps}

    torchvision.io.read_video = read_video


def main():
    from transformers import AutoProcessor

    stub_cv2()  # after transformers, which probes for torchaudio's spec
    stub_read_video()

    proc = AutoProcessor.from_pretrained(src, trust_remote_code=True)
    pkg = type(proc).__module__.rsplit(".", 1)[0]
    U = importlib.import_module(pkg + ".bailingmm_utils")
    V = importlib.import_module(pkg + ".bailingmm_utils_video")
    print("fetch_video:", U.fetch_video.__name__, "reader:", V.get_video_reader_backend())

    video, meta = U.fetch_video({"type": "video", "video": f"{ref}/clip.mp4"}, return_metadata=True)
    print("frames", tuple(video.shape), "resmp_fps", meta["resmp_fps"], "ts", list(meta["resmp_ts"]))
    ip = proc.image_processor
    enc = dict(ip(images=None, videos=[video], videos_timestamps_seconds=[meta["resmp_ts"]], return_tensors="pt"))
    man = json.load(open(f"{ref}/manifest.json"))["video"]
    text = proc._expand_video_tokens([man["text"]], enc)[0]
    ids = proc.tokenizer([text], return_tensors="pt")["input_ids"][0]
    print("grid", enc["video_grid_thw"].tolist(), "tokens", len(ids), "(png reference", man["tokens"], ")")
    labels = [t for t in text.split("<") if "seconds>" in t]
    print("labels", labels)
    px = enc["pixel_values_videos"].float().numpy()
    rp = np.load(f"{ref}/video_pixels.npy")
    print("pixels", px.shape, "png reference", rp.shape, "max diff", float(np.abs(px - rp).max()) if px.shape == rp.shape else "shapes differ")
    print("ids equal the png reference:", ids.numpy().tolist() == np.load(f"{ref}/video_ids.npy").reshape(-1).tolist())

    # fetch_video's sampling and sizing alone, for clip shapes the host test pins: (frames, fps, height, width)
    for frames, fps, h, w in ((8, 2.0, 256, 256), (300, 30.0, 360, 640), (1816, 30000 / 1001, 480, 854),
                              (30, 30.0, 64, 64), (90, 30.0, 1080, 1920), (7, 2.0, 100, 300)):
        n, idx = V.v1_sample_video(fps, frames, {})
        lo = V.VIDEO_MIN_PIXELS
        hi = max(V.VIDEO_TOTAL_PIXELS / n * V.FRAME_FACTOR, int(lo * 1.05))
        rh, rw = V.smart_resize(h, w, factor=V.IMAGE_FACTOR, min_pixels=lo, max_pixels=hi)
        smp = n / frames * fps
        ts = [i / smp for i in range(n)]
        if n % 2:
            ts.append(ts[-1])
        times = [f"{(ts[i] + ts[i + 1]) / 2:.1f}" for i in range(0, len(ts), 2)]
        print(f"case {frames} frames {fps:.3f} fps {h}x{w}: {n} frames {list(map(int, idx))} -> {rh}x{rw}, times {times}")


main()

"""vision_clip.py REF: REF/frame0..7.png as REF/clip.mp4, lossless RGB H.264 at 2 fps, read back with PyAV.

Run inside Docker on an image with PyAV (qwen4spark-zig:0.17.0); nothing is installed on the host."""
import sys
from fractions import Fraction
import av, numpy as np
from PIL import Image
ref = sys.argv[1]
frames = [np.asarray(Image.open(f"{ref}/frame{i}.png").convert("RGB")) for i in range(8)]
with av.open(f"{ref}/clip.mp4", "w") as out:
    s = out.add_stream("libx264rgb", rate=2)
    s.width, s.height, s.pix_fmt = frames[0].shape[1], frames[0].shape[0], "rgb24"
    s.options = {"crf": "0", "preset": "veryslow"}
    for i, a in enumerate(frames):
        f = av.VideoFrame.from_ndarray(a, format="rgb24"); f.pts = i; f.time_base = Fraction(1, 2)
        out.mux(s.encode(f))
    out.mux(s.encode())
with av.open(f"{ref}/clip.mp4") as c:
    st = c.streams.video[0]
    got = [f.to_ndarray(format="rgb24") for f in c.decode(st)]
    print(st.codec_context.name, st.codec_context.profile, st.average_rate, len(got), "frames")
print("pyav equal:", len(got) == 8 and all(np.array_equal(a, b) for a, b in zip(frames, got)))

"""The video library's frames of ref/clip.mp4 against ref/frame*.png, by sha256 of the packed RGB rows.

Run from ~/ling32-vision inside Docker (lib/libtfvideo.so, ref/, and the TensorFold tree at tf/)."""
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, "tf/tools/zig")
import numpy as np
from PIL import Image
from tfvideo_frames import Library

lib = Library(Path("lib/libtfvideo.so"))
data = Path("ref/clip.mp4").read_bytes()
rc, info = lib.open(data)
print("libtfvideo", lib.version, "open rc", rc, "frames", info.frames, "rate", f"{info.rate_num}/{info.rate_den}",
      f"{info.width}x{info.height}")
got, _, rc = lib.frames(data, list(range(8)))
want = [hashlib.sha256(np.ascontiguousarray(np.asarray(Image.open(f"ref/frame{i}.png").convert("RGB"))).tobytes())
        .hexdigest() for i in range(8)]
same = [h == want[i] for i, h in got]
print("frames rc", rc, "delivered", len(got), "equal to the PNGs:", sum(same), "of 8",
      "PASS" if len(got) == 8 and all(same) else "FAIL")

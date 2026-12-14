"""prep.py: the fixed G6 samples, made once on gx10 under ~/ling32-g6/data.

  python3 prep.py select DATA     pick 100 OmniDocBench pages and 100 MVBench items (needs the two JSON sets)
  python3 prep.py extract DATA    take the picked clips out of the MVBench zips (stdlib zipfile)
  python3 prep.py encode DATA     inside qwen4spark-zig (PyAV): each clip to H.264 mp4, cut to its start/end if
                                  MVBench gives one, longest side at most 720 pixels
  python3 prep.py manifest DATA   sha256 of every source file and every file sent, in DATA/manifest.json

Pinned: OmniDocBench (opendatalab/OmniDocBench, v1.5 on HF) at OMNI_REV, MVBench (OpenGVLab/MVBench) at MVB_REV.
"""
import hashlib, json, os, random, sys, zipfile

OMNI_REV = "aa1ee96d106dbe53d0ae59474d75c6e6d9b53fec"
MVB_REV = "230a2d4fac8900333c61754641c7a13e069ac9c6"
SEED = 20261215
# MVBench tasks whose clips are in a zip under 2 GB, with the zip and whether the item is cut to start/end (the
# official MVBench data_list). Left out: object_shuffle, action_count, state_change and character_order (an 11 GB
# zip), fine_grained_pose (NTU clips are not on the Hub) and episodic_reasoning (frames, not clips).
TASKS = {
    "action_antonym": ("ssv2_video.zip", False), "action_localization": ("sta.zip", True),
    "action_prediction": ("star.zip", True), "action_sequence": ("star.zip", True),
    "counterfactual_inference": ("clevrer.zip", False), "egocentric_navigation": ("vlnqa.zip", False),
    "fine_grained_action": ("Moments_in_Time_Raw.zip", False), "moving_attribute": ("clevrer.zip", False),
    "moving_count": ("clevrer.zip", False), "moving_direction": ("clevrer.zip", False),
    "object_existence": ("clevrer.zip", False), "object_interaction": ("star.zip", True),
    "scene_transition": ("scene_qa.zip", False), "unexpected_action": ("FunQA_test.zip", False),
}
DOC_TEXT = {"text_block", "title", "code_txt", "code_txt_caption", "reference", "equation_caption", "figure_caption",
            "figure_footnote", "table_caption", "table_footnote", "code_algorithm", "code_algorithm_caption"}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def select(d):
    pages = json.load(open(f"{d}/omnidocbench/OmniDocBench.json"))
    pages = sorted(pages, key=lambda p: p["page_info"]["image_path"])
    docs = []
    for p in random.Random(SEED).sample(pages, 100):
        blocks = sorted((b for b in p["layout_dets"] if b.get("category_type") in DOC_TEXT and not b.get("ignore")
                         and b.get("text")), key=lambda b: (b.get("order") is None, b.get("order") or 0))
        docs.append({"id": p["page_info"]["image_path"], "image": "omnidocbench/images/" + p["page_info"]["image_path"],
                     "attributes": p["page_info"].get("page_attribute", {}),
                     "gt_text": "\n".join(b["text"] for b in blocks)})
    vids, names = [], sorted(TASKS)
    for i, t in enumerate(names):
        items = json.load(open(f"{d}/mvbench/json/{t}.json"))
        n = 8 if i < 100 - 7 * len(names) else 7          # 14 tasks: 8 from the first two, 7 from the rest
        for k in sorted(random.Random(f"{SEED}-{t}").sample(range(len(items)), n)):
            it = items[k]
            vids.append({"id": f"{t}/{k}", "task": t, "zip": TASKS[t][0], "video": it["video"], "question": it["question"],
                         "candidates": it["candidates"], "answer": it["answer"],
                         "bound": [it["start"], it["end"]] if TASKS[t][1] else None,
                         "clip": f"mvbench/clips/{t}-{k}.mp4"})
    json.dump({"omnidocbench": docs, "mvbench": vids}, open(f"{d}/picked.json", "w"), indent=1, ensure_ascii=False)
    open(f"{d}/omni_images.txt", "w").write("".join(x["image"].split("/", 1)[1] + "\n" for x in docs))
    print(len(docs), "pages,", len(vids), "clips,", len({v['zip'] for v in vids}), "zips")


def extract(d):
    picked = json.load(open(f"{d}/picked.json"))
    os.makedirs(f"{d}/mvbench/src", exist_ok=True)
    byzip = {}
    for v in picked["mvbench"]:
        byzip.setdefault(v["zip"], []).append(v)
    for zname, vs in byzip.items():
        zs = [zipfile.ZipFile(f"{d}/mvbench/video/{z}") for z in (zname, "data0613.zip")]
        for v in vs:
            hit = None
            for z in zs:
                m = [n for n in z.namelist() if n == v["video"] or n.endswith("/" + v["video"])]
                if m:
                    hit = (z, sorted(m, key=len)[0])
                    break
            if hit is None:
                print("MISSING", v["id"], v["video"])
                continue
            out = f"{d}/mvbench/src/{v['task']}-{v['id'].split('/')[1]}{os.path.splitext(v['video'])[1]}"
            with hit[0].open(hit[1]) as src, open(out, "wb") as dst:
                dst.write(src.read())
            v["src"], v["member"] = os.path.relpath(out, d), f"{os.path.basename(hit[0].filename)}:{hit[1]}"
    json.dump(picked, open(f"{d}/picked.json", "w"), indent=1, ensure_ascii=False)


def encode(d):
    import av
    from fractions import Fraction
    picked = json.load(open(f"{d}/picked.json"))
    os.makedirs(f"{d}/mvbench/clips", exist_ok=True)
    for v in picked["mvbench"]:
        if "src" not in v:
            continue
        with av.open(f"{d}/{v['src']}") as inp:
            st = inp.streams.video[0]
            rate = Fraction(st.average_rate or 30).limit_denominator(1001)
            rate = min(rate, Fraction(30))
            frames = []
            for f in inp.decode(st):
                t = f.time or 0.0
                if v["bound"] and not (v["bound"][0] <= t <= v["bound"][1]):
                    continue
                frames.append(f)
        w, h = frames[0].width, frames[0].height
        s = min(1.0, 720 / max(w, h))
        w, h = max(2, int(w * s) // 2 * 2), max(2, int(h * s) // 2 * 2)
        with av.open(f"{d}/{v['clip']}", "w") as out:
            o = out.add_stream("libx264", rate=rate)
            o.width, o.height, o.pix_fmt, o.options = w, h, "yuv420p", {"crf": "18", "preset": "medium"}
            for i, f in enumerate(frames):
                g = f.reformat(width=w, height=h, format="yuv420p")
                g.pts, g.time_base = i, 1 / rate
                out.mux(o.encode(g))
            out.mux(o.encode())
        v["frames"], v["fps"], v["size"] = len(frames), float(rate), [w, h]
        print(v["id"], len(frames), "frames", float(rate), "fps", w, "x", h)
    json.dump(picked, open(f"{d}/picked.json", "w"), indent=1, ensure_ascii=False)


def manifest(d):
    picked = json.load(open(f"{d}/picked.json"))
    for x in picked["omnidocbench"]:
        x["sha256"] = sha(f"{d}/{x['image']}")
    for v in picked["mvbench"]:
        if "src" in v:
            v["src_sha256"], v["clip_sha256"] = sha(f"{d}/{v['src']}"), sha(f"{d}/{v['clip']}")
    picked["revisions"] = {"opendatalab/OmniDocBench": OMNI_REV, "OpenGVLab/MVBench": MVB_REV, "seed": SEED}
    json.dump(picked, open(f"{d}/manifest.json", "w"), indent=1, ensure_ascii=False)
    ok = sum("clip_sha256" in v for v in picked["mvbench"])
    print("manifest:", len(picked["omnidocbench"]), "pages,", ok, "clips ready of", len(picked["mvbench"]))


if __name__ == "__main__":
    {"select": select, "extract": extract, "encode": encode, "manifest": manifest}[sys.argv[1]](sys.argv[2])

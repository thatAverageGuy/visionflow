"""Summarize VisionFlow CPU stage timings and plot separate quality frontiers."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

from visionflow.qualification import evaluate


def read_events(path, clip, truth=False):
    for row in map(json.loads,path.read_text().splitlines()):
        yield ((clip,row["line"],row["direction"],"vehicle"),
               row["time" if truth else "crossing_time"])


def benchmark(root):
    packages = []
    for directory in sorted(root.iterdir()):
        file=directory/"runs.jsonl"
        if not file.is_file():
            continue
        group=defaultdict(list)
        for run in map(json.loads,file.read_text().splitlines()):
            if run["status"]!="ok":
                group[run["case"]].append({"status":"failed","returncode":run["returncode"]})
                continue
            detail=(directory/run["output"]/"profile_detail.jsonl").read_text().splitlines()
            profile=defaultdict(list)
            for frame in list(map(json.loads,detail))[1:]:
                for stage,value in frame["stages_ns"].items():
                    profile[stage].append(value/1e6)
            summary=run["summary"]
            group[run["case"]].append({
                "status":"ok","effective_fps":summary["frames"]/summary["wall_seconds"],
                "worker_seconds":run["worker_seconds"],"frames":summary["frames"],
                "detector_samples":summary["detection_frames"],"rss_kib":summary["peak_rss_kib"],
                "stage_median_after_first_ms":{k:median(v) for k,v in profile.items()},
            })
        packages.append({"suite":directory.name,"cases":dict(group)})
    return packages


def compare(root):
    doc=json.loads(Path("vehicle_manifest.json").read_text())["clips"]
    rows=[{"clip":c,"camera_group":c,"admitted":True} for c in doc]
    truth=[((clip,"gate",direction,"vehicle"),frame/5)
           for clip, metadata in doc.items() for frame,direction,_ in metadata["events"]]
    variants=[
        ("Full cadence","cache","development","full"),
        ("Fixed stride 2","cache","development","stride2"),
        ("Adaptive","cache","development","adaptive"),
        ("Adaptive measurement clock","cache","second-development","adaptive-measure"),
        ("YOLOX Tiny / ORT","live","development","tiny-ort"),
        ("YOLOX Tiny ROI / ORT","live","roi","tiny-ort-roi"),
        ("NanoDet FP32 / OpenCV","live","development","nanodet-fp32"),
        ("NanoDet INT8 / OpenCV","live","development","nanodet-int8"),
        ("NanoDet FP32 / ORT, .25","live","second-development","nanodet-fp32-ort-high"),
    ]
    plotted=[]
    for label,mode,directory,variant in variants:
        predictions=[]
        total_frames=calls=0
        wall=0.
        for row in rows:
            clip=row["clip"]
            path=root/directory/f"00-{clip}-{variant}"
            predictions.extend(read_events(path/"events.jsonl",clip))
            summary=json.loads((path/"manifest.json").read_text())["summary"]
            total_frames+=summary["frames"]
            calls+=summary["detection_frames"]
            wall+=summary["wall_seconds"]
        score=evaluate(rows,truth,predictions)
        plotted.append({"label":label,"mode":mode,"effective_fps":total_frames/wall,
                        "frames":total_frames,"detector_samples":calls,"accuracy":score})
    return plotted


def frontier(points):
    """Maximize both plotted coordinates."""
    return sorted({point for point in points
                   if not any(other != point and other[0] >= point[0] and other[1] >= point[1]
                              for other in points)})


def plot(rows,path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    for ax,mode,title,xlabel in zip(axes,("live","cache"),
                                  ("CPU inference and encoding","Cached scheduling ablation"),
                                  ("Effective worker FPS","Scored frames (%)"),strict=True):
        subset=[r for r in rows if r["mode"]==mode]
        xs=[r["effective_fps"] if mode=="live" else 100*r["detector_samples"]/r["frames"] for r in subset]
        ys=[r["accuracy"]["overall"]["f1"] for r in subset]
        pareto=frontier(list(zip(xs,ys,strict=True)))
        ax.plot(*zip(*pareto,strict=True),color="#176087",alpha=.45,linewidth=1)
        ax.scatter(xs,ys,c="#176087",s=35)
        for i, (x,y,row) in enumerate(zip(xs,ys,subset,strict=True)):
            offset=((8,8) if y < 0.95 else (8,-16))
            if mode=="cache" and row["label"]=="Adaptive":
                offset=(8,20)
            if row["label"].startswith("YOLOX Tiny ROI"):
                offset=(8,-16)
            ax.annotate(row["label"],(x,y),xytext=offset,textcoords="offset points",fontsize=8)
        ax.set(xlabel=xlabel,ylabel="Crossing F1",title=title,ylim=(-.05,1.1))
        ax.grid(alpha=.25)
        if mode=="cache":
            ax.set_xlim(45,120)
        else:
            ax.set_xlim(0, max(xs)*1.35)
    fig.suptitle("VisionFlow · 3 labeled vehicle crossings on previously inspected clips")
    fig.savefig(path,dpi=155)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    rows=compare(args.root)
    (args.output/"production-results.json").write_text(json.dumps({"profiles":benchmark(args.root),
                                                                  "development_comparison":rows},indent=2)+"\n")
    plot(rows,args.output/"quality-throughput.png")


if __name__=="__main__":
    main()

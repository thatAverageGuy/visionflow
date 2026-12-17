"""PyTorch eager CUDA detector benchmark on a fixed native-frame excerpt."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
from PIL import Image
import torch
from transformers import RTDetrImageProcessor, RtDetrV2ForObjectDetection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4), required=True)
    parser.add_argument("--precision", choices=("fp32", "fp16"), required=True)
    parser.add_argument("--pinned", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    started = perf_counter_ns()
    torch.cuda.init()
    initialized = perf_counter_ns()
    processor = RTDetrImageProcessor.from_pretrained(args.model, local_files_only=True)
    model = RtDetrV2ForObjectDetection.from_pretrained(args.model, local_files_only=True).eval().cuda()
    torch.cuda.synchronize()
    loaded = perf_counter_ns()
    print(json.dumps(dict(kind="startup", torch=torch.__version__, precision=args.precision,
                          batch=args.batch, pinned=args.pinned, cuda_init_ns=initialized-started, model_load_ns=loaded-initialized)),
          flush=True)

    for repeat in range(2):
        capture = cv2.VideoCapture(str(args.source), cv2.CAP_FFMPEG)
        if not capture.isOpened():
            raise RuntimeError("could not open fixture")
        try:
            for index in range(0, 12, args.batch):
                start = perf_counter_ns()
                frames = []
                for _ in range(args.batch):
                    ok, image = capture.read()
                    if not ok:
                        raise RuntimeError("fixture ended before the expected frame count")
                    frames.append(image)
                decoded = perf_counter_ns()
                images = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) for frame in frames]
                inputs = processor(images, return_tensors="pt")["pixel_values"]
                processed = perf_counter_ns()
                if args.pinned:
                    inputs = inputs.pin_memory()
                staged = perf_counter_ns()
                inputs = inputs.cuda(non_blocking=args.pinned)
                torch.cuda.synchronize()
                copied = perf_counter_ns()
                precision = (torch.autocast("cuda", dtype=torch.float16)
                             if args.precision == "fp16" else nullcontext())
                with torch.inference_mode(), precision:
                    outputs = model(pixel_values=inputs)
                    torch.cuda.synchronize()
                    inferred = perf_counter_ns()
                    results = processor.post_process_object_detection(
                        outputs, target_sizes=[frame.shape[:2] for frame in frames], threshold=.25)
                    detections = [
                        torch.column_stack((row["boxes"], row["scores"], row["labels"])).float().cpu().tolist()
                        for row in results
                    ]
                done = perf_counter_ns()
                print(json.dumps(dict(kind="batch", repeat=repeat, first_frame=index, count=args.batch,
                                      decode_ns=decoded-start, preprocess_ns=processed-decoded,
                                      host_staging_ns=staged-processed, host_to_device_ns=copied-staged,
                                      inference_ns=inferred-copied,
                                      postprocess_and_download_ns=done-inferred, total_ns=done-start,
                                      detections=detections,
                                      torch_peak_bytes=torch.cuda.max_memory_allocated())), flush=True)
        finally:
            capture.release()


if __name__ == "__main__":
    main()

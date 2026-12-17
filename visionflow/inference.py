"""Explicit CPU and experimental CUDA providers for ONNX detector exports."""
from pathlib import Path

import cv2


def cpu_forward(weights: Path, runtime: str, *, multiple: bool = False):
    if runtime == "opencv":
        net = cv2.dnn.readNet(str(weights))
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        names = net.getUnconnectedOutLayersNames() if multiple else None

        def forward(blob):
            net.setInput(blob)
            return net.forward(names) if multiple else (net.forward(),)

    elif runtime == "ort":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        net = ort.InferenceSession(str(weights), sess_options=options,
                                   providers=["CPUExecutionProvider"])
        name = net.get_inputs()[0].name

        def forward(blob):
            return net.run(None, {name: blob})

    elif runtime == "openvino":
        from openvino import Core

        net = Core().compile_model(str(weights), "CPU", {
            "INFERENCE_NUM_THREADS": "1", "NUM_STREAMS": "1",
            "PERFORMANCE_HINT": "LATENCY", "INFERENCE_PRECISION_HINT": "f32"
        })
        request = net.create_infer_request()

        def forward(blob):
            result = request.infer([blob])
            return tuple(result[port] for port in net.outputs)

    else:
        raise ValueError(f"unknown detector runtime {runtime}")
    return forward


def cuda_forward(weights: Path, graph: bool = False):
    """Use CUDA for the ONNX graph and fail on CPU operator placement.

    With ``graph`` the session replays a captured CUDA graph through fixed
    device buffers and the process uses blocking synchronization, so the host
    thread sleeps instead of spinning while the GPU works. Outputs matched the
    eager path bit for bit on both YOLOX exports; host CPU per call fell
    roughly 60% at the cost of about 1 ms of wake-up latency.
    """
    import ctypes

    import numpy as np
    import onnxruntime as ort

    if graph:
        # cudaDeviceScheduleBlockingSync; must precede primary context creation.
        code = ctypes.CDLL("libcudart.so.13").cudaSetDeviceFlags(4)
        if code not in (0, 36):  # 36: context already active, keep its flags
            raise RuntimeError(f"cudaSetDeviceFlags failed with {code}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    settings = {"use_tf32": "0", "cudnn_conv_algo_search": "HEURISTIC"}
    if graph:
        settings["enable_cuda_graph"] = "1"
    net = ort.InferenceSession(str(weights), sess_options=options,
                               providers=[("CUDAExecutionProvider", settings)])
    if net.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime CUDA provider failed to initialize")
    net.disable_fallback()
    name = net.get_inputs()[0].name
    if not graph:
        def forward(blob):
            return net.run(None, {name: blob})

        return forward

    bound = {}

    def forward(blob):
        if not bound:
            shape = tuple(net.get_inputs()[0].shape)
            if any(not isinstance(dim, int) for dim in shape):
                raise ValueError("CUDA graphs need a static ONNX input shape")
            source = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(blob), "cuda", 0)
            binding = net.io_binding()
            binding.bind_ortvalue_input(name, source)
            outputs = []
            for output in net.get_outputs():
                if any(not isinstance(dim, int) for dim in output.shape):
                    raise ValueError("CUDA graphs need static ONNX output shapes")
                value = ort.OrtValue.ortvalue_from_shape_and_type(output.shape, np.float32, "cuda", 0)
                binding.bind_ortvalue_output(output.name, value)
                outputs.append(value)
            bound.update(source=source, binding=binding, outputs=outputs, shape=blob.shape)
        elif blob.shape != bound["shape"] or blob.dtype != np.float32:
            raise ValueError("CUDA graph input shape or type changed")
        else:
            bound["source"].update_inplace(np.ascontiguousarray(blob))
        net.run_with_iobinding(bound["binding"])
        return [value.numpy() for value in bound["outputs"]]

    return forward

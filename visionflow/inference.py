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


def cuda_forward(weights: Path):
    """Use CUDA for the ONNX graph and fail on CPU operator placement."""
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    provider = ("CUDAExecutionProvider", {
        "use_tf32": "0",
        "cudnn_conv_algo_search": "HEURISTIC",
    })
    net = ort.InferenceSession(str(weights), sess_options=options, providers=[provider])
    if net.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("ONNX Runtime CUDA provider failed to initialize")
    net.disable_fallback()
    name = net.get_inputs()[0].name

    def forward(blob):
        return net.run(None, {name: blob})

    return forward

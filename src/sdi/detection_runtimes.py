"""The exported detector in ONNX Runtime on the CPU and in TensorRT on the GPU."""

from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from torchvision.models.detection import FCOS

from sdi.detector import DETECTION_SIZE, FloatArray, RawDetector
from sdi.preprocess import Tensor

# TensorRT reads newer opsets than OpenCV DNN, which is why this is not sdi.export.OPSET.
DETECTION_OPSET = 17
OUTPUTS = ("scores", "corners")

RawOutput = tuple[FloatArray, FloatArray]


class RuntimeUnavailableError(Exception):
    """TensorRT is not installed, or it could not build or load an engine."""


def export_detector(model: FCOS, path: Path, *, half: bool = False) -> Path:
    """Write the detector for batch 1 as ONNX, optionally with an FP16 network.

    TensorRT 11 takes the precision of every layer from the graph, so FP16 is chosen here and not
    when the engine is built. ``half`` converts ``model`` in place.
    """
    raw = RawDetector(model.cpu().eval(), half=half).eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        raw,
        (torch.zeros(1, 1, DETECTION_SIZE, DETECTION_SIZE),),
        str(path),
        input_names=["image"],
        output_names=list(OUTPUTS),
        opset_version=DETECTION_OPSET,
        dynamo=False,
    )
    return path


class OnnxDetector:
    """Run the exported detector with ONNX Runtime on the CPU."""

    def __init__(self, path: Path) -> None:
        self._session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    def __call__(self, tensor: Tensor) -> RawOutput:
        """Scores and corners of every cell for one preprocessed image."""
        scores, corners = self._session.run(list(OUTPUTS), {"image": tensor[np.newaxis]})
        return np.asarray(scores[0]), np.asarray(corners[0])


def _tensorrt() -> Any:
    try:
        import tensorrt  # noqa: PLC0415
    except ImportError as error:
        raise RuntimeUnavailableError(
            "TensorRT is not installed; run `uv sync --group tensorrt` on Windows with a CUDA GPU"
        ) from error
    return tensorrt


def build_engine(onnx_path: Path, engine_path: Path) -> Path:
    """Compile an ONNX file into a TensorRT engine for the GPU of this machine.

    An engine only runs on the GPU architecture, operating system and TensorRT version it was built
    with. Loading one executes code from the file, so only load engines you built yourself.

    Raises:
        RuntimeUnavailableError: If TensorRT is missing, cannot read the graph or cannot build it.
    """
    trt = _tensorrt()
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network()
    # The parser owns the weights, so it has to live until the engine is built.
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeUnavailableError(f"TensorRT cannot read {onnx_path}: {errors}")
    engine = builder.build_serialized_network(network, builder.create_builder_config())
    if engine is None:
        raise RuntimeUnavailableError(f"TensorRT could not build an engine from {onnx_path}")
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(engine))
    return engine_path


class TensorRtDetector:
    """Run a TensorRT engine of the detector on the current CUDA device."""

    def __init__(self, engine_path: Path) -> None:
        trt = _tensorrt()
        runtime = trt.Runtime(trt.Logger(trt.Logger.ERROR))
        self._engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeUnavailableError(f"TensorRT cannot load {engine_path} on this GPU")
        self._context = self._engine.create_execution_context()
        shapes = {
            self._engine.get_tensor_name(i): tuple(
                self._engine.get_tensor_shape(self._engine.get_tensor_name(i))
            )
            for i in range(self._engine.num_io_tensors)
        }
        self._buffers = {
            name: torch.empty(shape, dtype=torch.float32, device="cuda")
            for name, shape in shapes.items()
        }
        for name, buffer in self._buffers.items():
            self._context.set_tensor_address(name, buffer.data_ptr())
        self._stream = torch.cuda.current_stream()

    def __call__(self, tensor: Tensor) -> RawOutput:
        """Scores and corners of every cell for one preprocessed image."""
        self._buffers["image"].copy_(torch.from_numpy(tensor)[None])
        if not self._context.execute_async_v3(self._stream.cuda_stream):
            raise RuntimeUnavailableError("TensorRT inference failed")
        # .cpu() runs on the same stream and waits for it.
        scores, corners = (self._buffers[name][0].cpu().numpy() for name in OUTPUTS)
        return scores, corners

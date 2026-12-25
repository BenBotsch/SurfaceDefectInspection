import * as ort from 'onnxruntime-web/wasm';
import classes from './classes.json';
import { SIZE, toTensor, type GrayImage } from './preprocess';

export const CLASSES: readonly string[] = classes;

export interface Result {
  probabilities: number[];
  milliseconds: number;
}

// GitHub Pages sends no cross-origin isolation headers, so WebAssembly threads are unavailable.
ort.env.wasm.numThreads = 1;

export class ModelError extends Error {}

let session: Promise<ort.InferenceSession> | undefined;

export function loadModel(): Promise<ort.InferenceSession> {
  session ??= ort.InferenceSession.create('./model/model_int8.onnx').catch((cause) => {
    session = undefined; // the next image tries again
    throw new ModelError('the model could not be loaded', { cause });
  });
  return session;
}

export async function classify(image: GrayImage): Promise<Result> {
  const model = await loadModel();
  const start = performance.now();
  const input = new ort.Tensor('float32', toTensor(image), [1, 1, SIZE, SIZE]);
  const output = await model.run({ image: input });
  const milliseconds = performance.now() - start;
  return {
    probabilities: Array.from(output.probabilities!.data as Float32Array),
    milliseconds,
  };
}

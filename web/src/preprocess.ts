/**
 * The preprocessing of `src/sdi/preprocess.py` in SurfaceDefectInspection, without OpenCV.
 *
 * A canvas resizes differently from `cv2.resize`, which changes the probabilities. This module
 * therefore repeats OpenCV's 8-bit bilinear resize, including its fixed-point arithmetic.
 */

export const SIZE = 224;
const MEAN = Math.fround(0.449);
const STD = Math.fround(0.226);
const ONE = 2048; // OpenCV's INTER_RESIZE_COEF_SCALE

export interface GrayImage {
  data: Uint8Array;
  width: number;
  height: number;
}

/** OpenCV's RGB to grey conversion for RGBA pixels as a canvas returns them. */
export function toGray(rgba: Uint8ClampedArray, width: number, height: number): GrayImage {
  const data = new Uint8Array(width * height);
  for (let i = 0; i < data.length; i++) {
    const r = rgba[4 * i]!;
    const g = rgba[4 * i + 1]!;
    const b = rgba[4 * i + 2]!;
    data[i] = (r * 4899 + g * 9617 + b * 1868 + 8192) >> 14;
  }
  return { data, width, height };
}

/** Round half to even, as `cvRound` does. */
function roundEven(value: number): number {
  const rounded = Math.round(value);
  return rounded - value === 0.5 && rounded % 2 !== 0 ? rounded - 1 : rounded;
}

interface Tap {
  first: number;
  second: number;
  weightFirst: number;
  weightSecond: number;
}

function taps(source: number, target: number, clampFraction: boolean): Tap[] {
  const scale = source / target;
  return Array.from({ length: target }, (_, i) => {
    const position = Math.fround((i + 0.5) * scale - 0.5);
    let index = Math.floor(position);
    let fraction = Math.fround(position - index);
    // OpenCV resets the fraction at the border for columns but only clips the index for rows.
    if (clampFraction && (index < 0 || index >= source - 1)) {
      fraction = 0;
      index = Math.min(Math.max(index, 0), source - 1);
    }
    return {
      first: Math.min(Math.max(index, 0), source - 1),
      second: Math.min(Math.max(index + 1, 0), source - 1),
      weightFirst: roundEven(Math.fround(1 - fraction) * ONE),
      weightSecond: roundEven(fraction * ONE),
    };
  });
}

export function resizeBilinear(image: GrayImage, width: number, height: number): GrayImage {
  const out = new Uint8Array(width * height);
  const src = image.data;

  // Halving both sides is a 2 x 2 average in OpenCV, also with INTER_LINEAR.
  if (image.width === 2 * width && image.height === 2 * height) {
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const at = 2 * y * image.width + 2 * x;
        const sum = src[at]! + src[at + 1]! + src[at + image.width]! + src[at + image.width + 1]!;
        out[y * width + x] = (sum + 2) >> 2;
      }
    }
    return { data: out, width, height };
  }

  const columns = taps(image.width, width, true);
  const rows = taps(image.height, height, false);
  const horizontal = (row: number, c: Tap): number =>
    src[row * image.width + c.first]! * c.weightFirst +
    src[row * image.width + c.second]! * c.weightSecond;

  rows.forEach((r, y) => {
    columns.forEach((c, x) => {
      const upper = (r.weightFirst * (horizontal(r.first, c) >> 4)) >> 16;
      const lower = (r.weightSecond * (horizontal(r.second, c) >> 4)) >> 16;
      out[y * width + x] = (upper + lower + 2) >> 2;
    });
  });
  return { data: out, width, height };
}

/** Resize to 224 x 224 and normalise to the values the model expects. */
export function toTensor(image: GrayImage): Float32Array {
  const resized = resizeBilinear(image, SIZE, SIZE);
  return Float32Array.from(resized.data, (value) =>
    Math.fround(Math.fround(Math.fround(value / 255) - MEAN) / STD),
  );
}

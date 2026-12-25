import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { resizeBilinear, SIZE, toGray, toTensor } from '../src/preprocess';
import levels from './fixtures/levels.json';

const load = (name: string) =>
  JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8')) as {
    width: number;
    height: number;
    input: string;
    resized: string;
  };

const bytes = (base64: string) => new Uint8Array(Buffer.from(base64, 'base64'));

describe('resizeBilinear', () => {
  it.each(['200x200', '300x260', '448x448', '97x131', '640x224', '5x1'])(
    'matches cv2.resize for %s',
    (size) => {
      const { width, height, input, resized } = load(`resize-${size}`);

      const result = resizeBilinear({ data: bytes(input), width, height }, SIZE, SIZE);

      expect(result.data).toEqual(bytes(resized));
    },
  );
});

describe('toGray', () => {
  it('keeps grey pixels and weights colours as OpenCV does', () => {
    const rgba = new Uint8ClampedArray([7, 7, 7, 255, 255, 0, 0, 255]);

    expect(Array.from(toGray(rgba, 2, 1).data)).toEqual([7, 76]);
  });
});

describe('toTensor', () => {
  it('normalises every grey level exactly like Python', () => {
    const data = Uint8Array.from({ length: SIZE * SIZE }, (_, i) => i % 256);

    const tensor = toTensor({ data, width: SIZE, height: SIZE });

    expect(Array.from(tensor.slice(0, 256))).toEqual(levels);
  });
});

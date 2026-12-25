import { CLASSES, classify, loadModel, ModelError } from './classify';
import { toGray, type GrayImage } from './preprocess';
import './style.css';

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const input = element<HTMLInputElement>('file');
const preview = element<HTMLCanvasElement>('preview');
const status = element<HTMLParagraphElement>('status');
const results = element<HTMLOListElement>('results');
const samples = element<HTMLDivElement>('samples');

async function decode(blob: Blob): Promise<ImageBitmap> {
  // No colour management, so the pixel values stay the ones stored in the file.
  return createImageBitmap(blob, { colorSpaceConversion: 'none' });
}

function show(bitmap: ImageBitmap): GrayImage {
  preview.width = bitmap.width;
  preview.height = bitmap.height;
  const context = preview.getContext('2d', { willReadFrequently: true })!;
  context.drawImage(bitmap, 0, 0);
  const { data } = context.getImageData(0, 0, bitmap.width, bitmap.height);
  return toGray(data, bitmap.width, bitmap.height);
}

let latest = 0;

async function run(blob: Blob): Promise<void> {
  const request = ++latest;
  status.textContent = 'Classifying ...';
  results.replaceChildren();
  delete results.dataset.probabilities;
  preview.hidden = true;
  try {
    const bitmap = await decode(blob);
    if (request !== latest) return; // a slow decode must not overwrite a newer preview
    const { probabilities, milliseconds } = await classify(show(bitmap));
    if (request !== latest) return; // a newer image was chosen meanwhile
    preview.hidden = false;
    const ranked = probabilities
      .map((probability, index) => ({ probability, name: CLASSES[index]! }))
      .sort((a, b) => b.probability - a.probability);
    for (const { name, probability } of ranked) {
      const item = document.createElement('li');
      const meter = document.createElement('meter');
      meter.value = probability;
      const label = document.createElement('span');
      label.textContent = name.replaceAll('_', ' ');
      const value = document.createElement('span');
      value.textContent = `${(100 * probability).toFixed(1)} %`;
      item.append(label, meter, value);
      results.append(item);
    }
    results.dataset.probabilities = JSON.stringify(probabilities);
    status.textContent = `Inference took ${milliseconds.toFixed(0)} ms in your browser.`;
  } catch (error) {
    if (request !== latest) return;
    console.error(error);
    status.textContent =
      error instanceof ModelError
        ? 'The model could not be loaded.'
        : 'This file could not be classified. Please choose an image.';
  }
}

for (const name of CLASSES) {
  const button = document.createElement('button');
  button.type = 'button';
  const image = document.createElement('img');
  image.src = `./samples/${name}.jpg`;
  image.alt = `Sample: ${name.replaceAll('_', ' ')}`;
  button.append(image);
  button.addEventListener('click', async () => run(await (await fetch(image.src)).blob()));
  samples.append(button);
}

input.addEventListener('change', () => {
  const file = input.files?.[0];
  if (file) void run(file);
});

loadModel().then(
  () => {
    if (latest === 0) status.textContent = 'Model loaded. Pick a sample or your own image.';
  },
  (error) => {
    console.error(error);
    status.textContent = 'The model could not be loaded.';
  },
);

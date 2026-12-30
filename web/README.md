# Browser demo

The INT8 model of this project in the browser, with `onnxruntime-web` and no server. The page is
published with GitHub Pages from `main`.

## Run it

Needs Node 22.18 or newer. The model is not in git. Copy `runs/model_int8.onnx` to `public/model/`, or download
it from the release `model-int8-v1`.

```text
npm ci
npm run dev                      # development server
npm test                         # preprocessing against reference values from Python
npm run build                    # static site in dist/
npx playwright install chromium  # once
npm run e2e                      # the built site in a real browser
```

Reference values, from the repository root:

```text
uv run python web/scripts/make_fixtures.py          # after a change to the preprocessing
uv run python web/scripts/make_fixtures.py --model  # after a new model, also the test split
```

CI writes all reference values anew before the web tests, so a change in Python that the TypeScript
does not follow fails there.

With the test split written, `npm run e2e` also compares all of its images. That needs the dataset,
so CI does not run it.

## Limits

- Parity is checked for greyscale files. A colour JPEG is decoded by the browser, which can differ
  slightly from `cv2.imread` in greyscale mode. Images with transparency differ as well.
- The first visit downloads about 26 MB of runtime and model.
- WebAssembly runs single-threaded, because GitHub Pages sends no cross-origin isolation headers.

## Sample images

NEU surface defect database (K. Song and Y. Yan, 2013), cleaned release
[`KeenForgeAI/NEU-DET-corrected`](https://huggingface.co/datasets/KeenForgeAI/NEU-DET-corrected),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See the data licence in the
[project README](../README.md).

`public/preview.png` is the image for shared links, a 1200 x 630 screenshot of the demo after a
click on the first sample. It contains these images, so it carries their credit in the picture
and is not covered by the MIT licence of the code.

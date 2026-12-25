import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { expect, test, type Page } from '@playwright/test';

type Expected = Record<string, number[]>;

const load = (file: string): Expected => JSON.parse(readFileSync(file, 'utf8')) as Expected;

async function classify(page: Page, file: string): Promise<number[]> {
  const results = page.locator('#results');
  await results.evaluate((list) => delete (list as HTMLElement).dataset.probabilities);
  await page.locator('#file').setInputFiles([]);
  await page.locator('#file').setInputFiles(file);
  await expect(results).toHaveAttribute('data-probabilities', /\[/);
  return JSON.parse((await results.getAttribute('data-probabilities'))!) as number[];
}

/** Largest difference to Python over all files, and the files with another predicted class. */
async function compare(page: Page, expected: Expected) {
  let largest = 0;
  const disagreements: string[] = [];
  for (const [file, want] of Object.entries(expected)) {
    const got = await classify(page, file);
    got.forEach((value, i) => (largest = Math.max(largest, Math.abs(value - want[i]!))));
    if (got.indexOf(Math.max(...got)) !== want.indexOf(Math.max(...want))) {
      disagreements.push(file);
    }
  }
  return { largest, disagreements };
}

test('the samples get the same probabilities as in Python', async ({ page }) => {
  const expected = Object.fromEntries(
    Object.entries(load('e2e/expected.json')).map(([name, p]) => [
      path.resolve('public/samples', name),
      p,
    ]),
  );
  await page.goto('/');

  const { largest, disagreements } = await compare(page, expected);

  console.log(`samples: largest difference ${largest}`);
  expect(disagreements).toEqual([]);
  // WebAssembly and the native kernels round INT8 differently by at most this much.
  expect(largest).toBeLessThan(0.01);
});

test('a sample button shows six ranked classes', async ({ page }) => {
  await page.goto('/');

  await page.getByRole('button', { name: 'Sample: patches' }).click();

  await expect(page.locator('#results li')).toHaveCount(6);
  await expect(page.locator('#results li').first()).toContainText('patches');
});

test('a file that is no image is reported', async ({ page }) => {
  await page.goto('/');

  await page
    .locator('#file')
    .setInputFiles({ name: 'notes.txt', mimeType: 'text/plain', buffer: Buffer.from('no image') });

  await expect(page.locator('#status')).toContainText('could not be classified');
});

test('the whole test split agrees with Python', async ({ page }) => {
  const file = 'e2e/full-split/expected.json';
  test.skip(!existsSync(file), 'needs the dataset, see scripts/make_fixtures.py --full');
  test.setTimeout(600_000);
  const expected = load(file);
  await page.goto('/');

  const { largest, disagreements } = await compare(page, expected);

  console.log(
    `${Object.keys(expected).length} test images: largest difference ${largest}, ` +
      `${disagreements.length} other classes`,
  );
  expect(disagreements).toEqual([]);
});

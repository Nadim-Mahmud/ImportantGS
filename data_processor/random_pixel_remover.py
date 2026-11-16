"""Copy COLMAP datasets and replace random image pixels with black."""

import argparse
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--input-dir', type=Path,
        default=Path(__file__).resolve().parents[1] / 'datasets/tandt_db',
    )
    parser.add_argument('--drop-rates', type=float, nargs='+', default=[0.30, 0.50])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    source = args.input_dir.resolve()
    if not source.is_dir():
        parser.error(f'Dataset does not exist: {source}')
    if any(not 0 < rate < 1 for rate in args.drop_rates):
        parser.error('Drop rates must be between 0 and 1 (exclusive).')
    destinations = [
        source.with_name(f'{source.name}_{round(rate * 100)}')
        for rate in args.drop_rates
    ]
    if len(set(destinations)) != len(destinations):
        parser.error('Drop rates must produce distinct percentage suffixes.')
    for destination in destinations:
        if destination.exists():
            parser.error(f'Refusing to overwrite existing dataset: {destination}')

    extensions = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'}
    images = sorted(
        path for path in source.rglob('*')
        if path.is_file() and path.parent.name == 'images'
        and path.suffix.lower() in extensions
    )
    if not images:
        parser.error(f'No supported images found under {source}')

    for rate, destination in zip(args.drop_rates, destinations):
        shutil.copytree(source, destination)
        rng = np.random.default_rng(args.seed)
        for image_path in tqdm(images, desc=f'Dropping {rate:.0%} of pixels'):
            with Image.open(image_path) as image:
                pixels = np.array(image.convert('RGB'))
            count = pixels.shape[0] * pixels.shape[1]
            dropped = rng.choice(count, size=round(count * rate), replace=False)
            pixels.reshape(-1, 3)[dropped] = 0
            # Keep original filenames for COLMAP, but encode losslessly so JPEG
            # compression cannot alter retained pixels or the black mask.
            Image.fromarray(pixels).save(
                destination / image_path.relative_to(source), format='PNG'
            )
        print(f'Created {destination} ({len(images)} images, seed={args.seed})')


if __name__ == '__main__':
    main()

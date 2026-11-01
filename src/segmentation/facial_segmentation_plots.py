from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from PIL import Image, ImageOps

if __package__:
    from .segmentation_utils import FaceSegmenter
else:
    from segmentation_utils import FaceSegmenter


def main():
    folder = Path(__file__).resolve().parents[2] / 'data' / 'segmentation_test'
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    images = sorted(path for path in folder.iterdir()
                    if path.is_file() and path.suffix.lower() in extensions)
    if not images:
        raise FileNotFoundError(f'Keine Testbilder gefunden in {folder}')

    segmenter = FaceSegmenter()
    # Give each class a fixed color and use black for the background.
    cmap = ListedColormap(['black', *plt.get_cmap('tab20').colors])
    norm = BoundaryNorm(range(cmap.N + 1), cmap.N)
    legend_handles = [
        Patch(facecolor=cmap(norm(index)), label=name)
        for index, name in segmenter.feature_names.items()
    ]
    fig, axes = plt.subplots(len(images), 2, figsize=(13, 4 * len(images)),
                             squeeze=False, constrained_layout=True)

    # Reserve space beside the image columns for the shared legend.
    fig.get_layout_engine().set(rect=(0, 0, 0.78, 1))
    fig.legend(handles=legend_handles, title='Merkmale', loc='upper left',
               bbox_to_anchor=(0.79, 0.99))

    for row, path in enumerate(images):
        print(f'Verarbeite {row + 1}/{len(images)}: {path.name}')
        with Image.open(path) as opened:
            original = ImageOps.exif_transpose(opened).convert('RGB')
        labels = segmenter.segment(original)
        has_faces = bool(labels.any())
        axes[row, 0].imshow(original)
        axes[row, 0].set_title(f'{path.name} – Original')
        axes[row, 1].imshow(labels.cpu().numpy(), cmap=cmap, norm=norm,
                            interpolation='nearest')
        axes[row, 1].set_title('Segmentierung' if has_faces else 'Kein Gesichtsmerkmal erkannt')
        for axis in axes[row]:
            axis.axis('off')

    plt.show()


if __name__ == '__main__':
    main()


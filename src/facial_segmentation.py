from pathlib import Path

import facer
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import torch


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    folder = Path(__file__).resolve().parents[1] / 'data' / 'segmentation_test'
    extensions = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
    images = sorted(path for path in folder.iterdir()
                    if path.is_file() and path.suffix.lower() in extensions)
    if not images:
        raise FileNotFoundError(f'Keine Testbilder gefunden in {folder}')

    face_detector = facer.face_detector('retinaface/mobilenet', device=device)
    face_parser = facer.face_parser('farl/celebm/448', device=device)
    # Give each class a fixed color and use black for the background.
    cmap = ListedColormap(['black', *plt.get_cmap('tab20').colors])
    norm = BoundaryNorm(range(cmap.N + 1), cmap.N)
    feature_names = {
        'background': 'Hintergrund', 'neck': 'Hals', 'face': 'Gesichtshaut',
        'cloth': 'Kleidung', 'rr': 'Rechtes Ohr', 'lr': 'Linkes Ohr',
        'rb': 'Rechte Augenbraue', 'lb': 'Linke Augenbraue',
        're': 'Rechtes Auge', 'le': 'Linkes Auge', 'nose': 'Nase',
        'imouth': 'Mundinnenraum', 'llip': 'Unterlippe', 'ulip': 'Oberlippe',
        'hair': 'Haare', 'eyeg': 'Brille', 'hat': 'Hut',
        'earr': 'Ohrringe', 'neck_l': 'Halskette',
    }
    legend_handles = [
        Patch(facecolor=cmap(norm(index)), label=feature_names.get(name, name))
        for index, name in enumerate(face_parser.label_names)
    ]
    fig, axes = plt.subplots(len(images), 2, figsize=(13, 4 * len(images)),
                             squeeze=False, constrained_layout=True)

    # Reserve space beside the image columns for the shared legend.
    fig.get_layout_engine().set(rect=(0, 0, 0.78, 1))
    fig.legend(handles=legend_handles, title='Features', loc='upper left',
               bbox_to_anchor=(0.79, 0.99))

    for row, path in enumerate(images):
        print(f'Verarbeite {row + 1}/{len(images)}: {path.name}')
        original = facer.read_hwc(str(path))
        image = facer.hwc2bchw(original).to(device=device)
        with torch.inference_mode():
            faces = face_detector(image)
            has_faces = len(faces['rects']) > 0
            labels = torch.zeros(image.shape[-2:], dtype=torch.long, device=device)
            if has_faces:
                faces = face_parser(image, faces)
                face_labels = faces['seg']['logits'].argmax(dim=1)
                # Combine foreground regions from all detected faces.
                for face_mask in face_labels:
                    labels = torch.where(face_mask != 0, face_mask, labels)

        axes[row, 0].imshow(original.cpu().numpy())
        axes[row, 0].set_title(f'{path.name} – Original')
        axes[row, 1].imshow(labels.cpu().numpy(), cmap=cmap, norm=norm,
                            interpolation='nearest')
        axes[row, 1].set_title('Segmentierung' if has_faces else 'Kein Gesicht erkannt')
        for axis in axes[row]:
            axis.axis('off')

    plt.show()


if __name__ == '__main__':
    main()


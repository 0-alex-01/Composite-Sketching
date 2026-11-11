"""Run one unquantized FLUX.1 Kontext edit locally (requires enough RAM/VRAM)."""

import argparse
from pathlib import Path

from .kontext_utils import FluxKontextEditor, load_image, plot_comparison


def main(argv=None):
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=root / 'data/segmentation_test/05555.png')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--guidance', type=float, default=2.5)
    parser.add_argument('--max-side', type=int, default=512)
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--cpu-offload', action='store_true')
    parser.add_argument('--output', type=Path, default=root / 'data/flux_kontext_results')
    args = parser.parse_args(argv)
    if args.max_side < 16:
        parser.error('--max-side muss mindestens 16 sein.')
    original = load_image(args.image)
    scale = min(1.0, args.max_side / max(original.size))
    size = tuple(max(16, round(d * scale / 16) * 16) for d in original.size)
    from PIL import Image
    working_image = original.resize(size, Image.Resampling.LANCZOS)
    editor = FluxKontextEditor(args.device, local_files_only=args.local_files_only,
                              cpu_offload=args.cpu_offload)
    result = editor.edit(working_image, args.prompt, seed=args.seed,
                         num_inference_steps=args.steps, guidance_scale=args.guidance)
    from datetime import datetime, timezone
    output = args.output / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output.mkdir(parents=True, exist_ok=False)
    original.save(output / 'original.png')
    working_image.save(output / 'model_input.png')
    result.save(output / 'raw.png')
    figure = plot_comparison(working_image, result)
    figure.savefig(output / 'comparison.png', dpi=140)
    import matplotlib.pyplot as plt
    plt.close(figure)
    print(output)
    return result


if __name__ == '__main__':
    main()

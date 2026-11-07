"""Expand a binary nose mask so FLUX can replace the original nose edges."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image


def expand_nose_mask(mask, horizontal=8, vertical=6):
    """Dilate by pixel margins; return an image-sized CPU uint8 0/1 tensor.

    Only pass a binary nose mask, not a segmentation class map. The original
    nose stays entirely editable, with extra room to regenerate nearby skin.
    Margins are measured in original-image pixels and clipped at image edges.
    """
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2 or not mask.numel():
        raise ValueError('Expected a nonempty H x W binary tensor.')
    if not (set(torch.unique(mask).tolist()) <= {0, 1}
            or set(torch.unique(mask).tolist()) <= {0, 255}):
        raise ValueError('Expected a binary nose mask (0/1 or 0/255).')
    for margin in (horizontal, vertical):
        if type(margin) is not int or margin < 0:
            raise ValueError('Margins must be nonnegative integers.')
    selected = (mask.detach().cpu() != 0).float()[None, None]
    if not selected.any():
        raise ValueError('The input nose mask is empty; check the segmentation.')
    padded = F.pad(selected, (horizontal, horizontal, vertical, vertical))
    result = F.max_pool2d(padded, (2 * vertical + 1, 2 * horizontal + 1), stride=1)
    result = result[0, 0].to(torch.uint8)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mask', required=True, type=Path, help='Binary nose .pt mask.')
    parser.add_argument('--output', required=True, type=Path, help='Destination .pt file.')
    parser.add_argument('--horizontal', type=int, default=8, help='Pixels added per side (default: 8).')
    parser.add_argument('--vertical', type=int, default=6, help='Pixels added at top/bottom (default: 6).')
    parser.add_argument('--preview', type=Path, help='Optional black/white PNG preview.')
    args = parser.parse_args(argv)
    if args.mask.resolve() == args.output.resolve():
        parser.error('--output must differ from --mask to preserve the original.')
    if args.preview is not None and args.preview.resolve() in {
        args.mask.resolve(), args.output.resolve(),
    }:
        parser.error('--preview must differ from the input and output paths.')
    mask = torch.load(args.mask, map_location='cpu', weights_only=True)
    result = expand_nose_mask(mask, args.horizontal, args.vertical)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)
    if args.preview is not None:
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(result.numpy() * 255).save(args.preview)
    return result


if __name__ == '__main__':
    main()

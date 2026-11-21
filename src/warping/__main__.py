"""Start the visual chooser, or use FEATURE [editor arguments] directly."""
import argparse
import importlib
import sys

FEATURES = ('eyes', 'nose', 'lips', 'ears', 'neck', 'face', 'cloth',
            'eyebrows', 'hair', 'mouth', 'upper_lip', 'lower_lip', 'background')


def main():
    if len(sys.argv) == 1 or sys.argv[1:] == ['--gui']:
        from .launcher import choose_edit
        selection = choose_edit()
        if selection is None:
            return
        dispatch(*selection)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gui', action='store_true', help='Bild und Bereich im Fenster auswählen (auch ohne Argumente)')
    parser.add_argument('feature', choices=FEATURES)
    args = parser.parse_args(sys.argv[1:2])
    dispatch(args.feature, sys.argv[2:])


def dispatch(feature, options):
    """Keep the existing editors and their persistence behavior as the only path."""
    arguments = sys.argv
    try:
        sys.argv = [f'{arguments[0]} {feature}', *options]
        importlib.import_module(f'src.warping.{feature}.editor').main()
    finally:
        sys.argv = arguments


if __name__ == '__main__':
    main()

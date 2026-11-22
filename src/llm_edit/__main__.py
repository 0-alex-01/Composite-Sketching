"""Run with python -m src.llm_edit --help."""
import argparse
import json
from pathlib import Path

from .catalog import describe_catalog
from .interpreter import DEFAULT_MODEL, MESSAGES, interpret
from .runner import execute
from .local_model import STRONG_MODEL


def main():
    parser = argparse.ArgumentParser(description='Text -> validierte Anweisung -> lokales Warping.')
    entry = parser.add_mutually_exclusive_group()
    entry.add_argument('--text', help='Ohne diese Option wird die Anweisung im Terminal abgefragt.')
    entry.add_argument('--interactive', action='store_true', help='Mehrere unabhängige Anfragen mit geladenem Modell; /exit beendet.')
    parser.add_argument('--image', type=Path)
    parser.add_argument('--edit', type=Path, action='append', default=[], help='Bildgebundene edit.json; mehrfach möglich.')
    parser.add_argument('--model', type=Path, help='Lokale GGUF-Datei; Standard hängt vom gewählten Modus ab.')
    parser.add_argument('--semantic', action='store_true', help='Experimenteller Qwen3-Vergleich: vollständige Interpretation durch das Modell, ohne deutsche Wortregeln.')
    parser.add_argument('--output', type=Path, help='Ausgabewurzel; Standard unter data/warping/runs.')
    parser.add_argument('--interpret-only', action='store_true', help='Nur LLM-Interpretation, keine Bildänderung.')
    parser.add_argument('--catalog', action='store_true', help='Erlaubte Änderungen anzeigen; kein Modellstart.')
    args = parser.parse_args()
    args.model = args.model or (STRONG_MODEL if args.semantic else DEFAULT_MODEL)
    if args.catalog:
        print(json.dumps(describe_catalog(), ensure_ascii=False, indent=2))
        return
    try:
        if not args.interpret_only and (not args.image or not args.edit):
            raise ValueError('--image und mindestens eine --edit-Datei erforderlich.')
        # Check annotations before loading the local model.
        if not args.interpret_only:
            from PIL import Image, ImageOps
            from .runner import load_annotations
            with Image.open(args.image) as opened:
                load_annotations(ImageOps.exif_transpose(opened).convert('RGB'), args.edit)
        else:
            print('Interpretationsmodus: Es wird kein Bild bearbeitet oder gespeichert.')
        while True:
            text = args.text if args.text is not None else input('Gewünschte Änderung (/exit beendet): ')
            if args.interactive and text.strip() == '/exit':
                break
            if args.semantic:
                from .semantic import interpret_semantic
                decision = interpret_semantic(text, model=args.model)
            else:
                decision = interpret(text, model=args.model)
            if args.interpret_only:
                print(json.dumps(decision, ensure_ascii=False, indent=2))
                if decision['status'] != 'edit':
                    print(MESSAGES[decision['reason']])
            else:
                outcome = execute(decision, args.image, args.edit, output=args.output, text=text, model=str(args.model))
                print(outcome['message'])
                if outcome.get('result'):
                    print('Ergebnis: '+outcome['result'])
            if not args.interactive:
                break
    except (ValueError, KeyError, TypeError, OSError, EOFError, RuntimeError) as error:
        parser.exit(2, f'Keine Änderung: {error}\n')


if __name__ == '__main__':
    main()

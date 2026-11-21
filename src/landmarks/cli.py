"""Detect MediaPipe landmarks and export validated warping recipes."""
import argparse
from pathlib import Path
import sys
from src.warping.common.artifacts import run_path
from .mapping import FEATURES, build_annotations
from .model import ROOT, MODEL_PATH


def start_warp(feature, image_path, recipe, regions, side='both'):
    from src.warping.__main__ import dispatch
    options=['--image',str(image_path),'--edit',str(recipe),'--preview']
    if feature in ('eyes','eyebrows'):
        names=('image-left','image-right') if side=='both' else (side,)
        if not set(names)<=set(regions):
            raise ValueError('Nicht alle ausgewählten Seiten sind gültig erkannt. Einzelne Seite wählen oder manuell markieren.')
        options+=['--eyes' if feature=='eyes' else '--regions',side]
    dispatch(feature,options)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image',type=Path,help='Ohne Bildpfad öffnet sich die Bildauswahl mit Kontrollansicht.')
    parser.add_argument('--model',type=Path,default=MODEL_PATH)
    parser.add_argument('--face-index',type=int,help='Bei mehreren Gesichtern explizit auswählen, ab 0.')
    parser.add_argument('--features',nargs='+',choices=FEATURES,default=list(FEATURES))
    parser.add_argument('--output',type=Path,help='Basisordner für einen eigenen Zeitstempellauf.')
    parser.add_argument('--show',action='store_true',help='Kontrollansicht mit Auswahl zum Warping öffnen.')
    parser.add_argument('--warp',choices=FEATURES,help='Direkt die bestehende Warping-Vorschau mit diesen Punkten starten.')
    parser.add_argument('--side',choices=['both','image-left','image-right'],default='both')
    args=parser.parse_args(argv)
    try:
        from .detector import FaceLandmarkDetector,load_image
        from .export import save_detection
        from .review import choose_image,review
        selected_dialog=args.image is None
        if selected_dialog:
            chosen=choose_image()
            if not chosen:
                return None
            args.image=Path(chosen)
        if args.warp and args.warp not in args.features:
            raise ValueError('--warp muss in der Auswahl unter --features enthalten sein.')
        image=load_image(args.image)
        with FaceLandmarkDetector(args.model) as detector:
            detection=detector.detect(image,args.face_index)
        annotations,failures=build_annotations(detection['pixel_xy'],image.size,args.features)
        folder=run_path(args.output or ROOT/'data'/'landmarks'/'runs','mediapipe',args.image)
        recipes=save_detection(folder,args.image,image,detection,annotations,failures)
        print(f'Erkannt: 478 Punkte, Gesicht {detection["face_index"]+1} von {detection["detected_faces"]}.')
        for name in ('original.png','landmarks.png','mapped_features.png','landmarks.json','report.json'):
            print(f'{name}: {(folder/name).resolve()}')
        for feature,path in recipes.items():
            print(f'{feature}: {path.resolve()}')
        for feature,reasons in failures.items():
            for region,message in reasons.items():
                print(f'Nicht exportiert: {feature}/{region}: {message}',file=sys.stderr)
        feature=args.warp
        if not feature and (args.show or selected_dialog):
            selected=review(image,detection,annotations,failures,initial_side=args.side)
            if selected:
                feature,args.side=selected
        if feature:
            if feature not in recipes:
                raise ValueError(f'{feature}: keine gültigen Landmarken exportiert; report.json prüfen oder manuell markieren.')
            start_warp(feature,args.image,recipes[feature],annotations[feature],args.side)
        return folder
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as error:
        parser.error(str(error))


if __name__=='__main__':
    main()

import argparse
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description='FFHQ vorbereiten und inkrementell einbetten; keine impliziten Downloads.')
    commands=parser.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare')
    prep.add_argument('--root',default='daten')
    prep.add_argument('--output',default='.cache/ffhq')
    prep.add_argument('--config',type=Path)
    prep.add_argument('--limit',type=int)
    prep.add_argument('--rebuild',action='store_true')
    prep.add_argument('--workers',default='auto',help='auto oder 1–16 Prozesse; CPU/RAM begrenzen die tatsächliche Zahl')
    prep.add_argument('--batch-size',type=int,default=32,help='Maximal wartende Bildaufträge, keine Bilder/s-Garantie')
    prep.add_argument('--checkpoint-every',type=int,default=100,help='SQLite-Ergebnisse pro Transaktion')
    prep.add_argument('--progress-every',type=int,default=100,help='Fortschritt nach so vielen Bildern oder spätestens nach 5 Sekunden')
    prep.add_argument('--hand-model',type=Path,help='Optional vorhandenes MediaPipe-Handmodell; kein Download')
    prep.add_argument('--segment-occlusions',action='store_true',help='Zusätzliche FACER-Sichtbarkeit; benötigt vorhandene Gewichte und RAM')
    embed=commands.add_parser('embed')
    embed.add_argument('--prepared',default='.cache/ffhq')
    embed.add_argument('--output',default='.cache/ffhq-index')
    embed.add_argument('--model',choices=('hf-clip','siglip2'),default='siglip2')
    embed.add_argument('--device',default='auto')
    embed.add_argument('--batch-size',type=int,default=4)
    embed.add_argument('--include-review',action='store_true')
    embed.add_argument('--allow-download',action='store_true')
    embed.add_argument('--rebuild',action='store_true')
    rebind=commands.add_parser('rebind',help='Colab-Index nach lokalem Entpacken an vorhandene Originale binden')
    rebind.add_argument('--index',default='.cache/ffhq-index')
    rebind.add_argument('--root',required=True,type=Path)
    args=parser.parse_args()
    try:
        if args.command=='prepare':
            from .prepare import prepare
            config=json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
            if args.hand_model:config['hand_model']=str(args.hand_model.expanduser().resolve())
            if args.segment_occlusions:config['segment_occlusions']=True
            prepare(args.root,args.output,limit=args.limit,rebuild=args.rebuild,
                    config=config,workers='auto' if args.workers=='auto' else int(args.workers),
                    batch_size=args.batch_size,checkpoint_every=args.checkpoint_every,progress_every=args.progress_every)
        elif args.command=='rebind':
            import hashlib
            from .embeddings import SearchIndex
            from .prepare import atomic_json
            index=SearchIndex(args.index);root=args.root.expanduser().resolve()
            for record in index.index['images']:
                path=(root/record['relative_path']).resolve()
                if not path.is_relative_to(root):raise ValueError('Ungültiger relativer Bildpfad.')
                with path.open('rb') as stream:sha=hashlib.file_digest(stream,'sha256').hexdigest()
                if sha!=record['sha256']:raise ValueError(f'Original passt nicht zum Index: {path}')
            index.index['root']=str(root)
            atomic_json(index.directory/'index.json',index.index)
            print(f'{len(index.ids)} Bildzuordnungen geprüft; Index an {root} gebunden.')
        else:
            from .embeddings import HFEncoder,build_index
            encoder=HFEncoder(args.model,device=args.device,allow_download=args.allow_download)
            build_index(args.prepared,args.output,encoder,batch_size=args.batch_size,
                        include_review=args.include_review,rebuild=args.rebuild)
    except (ValueError,OSError,RuntimeError) as error:
        parser.exit(2,str(error)+'\n')


if __name__=='__main__':main()

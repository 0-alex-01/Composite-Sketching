"""CLI equivalent of the notebook; no implicit large downloads or labels."""
import argparse
import json
from pathlib import Path

from evaluation.scripts.poster_gallery import freeze_gallery,freeze_protocol,sample_gallery
from evaluation.scripts.poster_retrieval import catalog,run_models,read_results
from evaluation.scripts.poster_review import prepare_review,evaluate
from evaluation.scripts.poster_figures import export_grids,export_blind,hit_chart
from evaluation.scripts.poster_smoke import smoke


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--filter-manifest',required=True)
    parser.add_argument('--data-root')
    parser.add_argument('--output',required=True)
    parser.add_argument('--batch',default='auto')
    parser.add_argument('--expected-count',type=int)
    parser.add_argument('--expected-source-count',type=int)
    parser.add_argument('--sample-size',type=int)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--population-gallery',help='Existing full frozen gallery directory; enables reuse without another source scan.')
    parser.add_argument('--guidelines-file',help='UTF-8 text with predeclared rating guidelines.')
    parser.add_argument('--models',nargs='+',choices=list(catalog()),default=['clip','farl','flip','flip_itm'])
    parser.add_argument('--model-cache',default='.cache/face_retrieval/models')
    parser.add_argument('--cache-root',action='append',default=[])
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--language',choices=['de','en'],default='de')
    parser.add_argument('--pair',nargs=2,default=['P05','P06'])
    parser.add_argument('--allow-download',action='store_true')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--skip-models',action='store_true')
    parser.add_argument('--evaluate',action='store_true',help='Only after actual human annotations; never creates labels.')
    args=parser.parse_args();output=Path(args.output);experiment=output/args.language
    population=Path(args.population_gallery) if args.population_gallery else output/('population-gallery' if args.sample_size is not None else 'gallery')
    gallery=freeze_gallery(args.filter_manifest,population,data_root=args.data_root,batch=args.batch,
        expected_count=args.expected_count,expected_source_count=args.expected_source_count)
    if args.sample_size is not None:
        gallery=sample_gallery(population,output/'gallery',size=args.sample_size,seed=args.seed,data_root=args.data_root)
        args.cache_root.append(str(population.parent/args.language/'indexes'))
    prompts=json.loads((Path(__file__).resolve().parents[1]/'datasets/embedding_poster_prompts.json').read_text(encoding='utf-8'))
    guidelines=Path(args.guidelines_file).read_text(encoding='utf-8') if args.guidelines_file else None
    protocol=freeze_protocol(experiment,prompts,language=args.language,seed=args.seed,guidelines=guidelines)
    print('Galerie:',gallery['batch'],gallery['count'],'Bilder',gallery['fingerprint'])
    if args.smoke:print('Technischer Smoke-Test:',smoke(gallery,experiment/'technical-smoke')['passed'])
    if not args.skip_models:
        print(run_models(output/'gallery',experiment,[catalog()[k] for k in args.models],
            cache_roots=args.cache_root,model_cache=args.model_cache,device=args.device,
            allow_download=args.allow_download,batch_size=args.batch_size))
    results,_=read_results(experiment,gallery)
    tasks,key=prepare_review(experiment,gallery,protocol,results)
    export_grids(experiment,gallery,protocol,results,args.models,pair=args.pair)
    export_blind(experiment,gallery,tasks,key)
    if args.evaluate:
        metrics=evaluate(experiment,gallery,protocol,results,args.models);hit_chart(experiment,metrics)
        print((experiment/'auswertung.txt').read_text(encoding='utf-8'))
    print('Ausgaben:',experiment,'| Manuelle Bewertung:',experiment/'blind/annotations.csv')


if __name__=='__main__':main()

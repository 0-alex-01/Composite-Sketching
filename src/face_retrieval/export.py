"""Publication-friendly comparison figures and self-describing experiment exports."""
import csv
import json
from pathlib import Path
import textwrap

from .dataset import read_rgb, resolve_image
from .models import REGISTRY


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    with Path(path).open('w', newline='', encoding='utf-8-sig') as stream:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def comparison_figure(dataset, rows, query, path, *, top_k=5):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    models = list(dict.fromkeys(row['model'] for row in rows))
    if not models: raise ValueError('Keine Ergebnisse für die Abbildung.')
    figure = Figure(figsize=(top_k * 2.3 + 2, len(models) * 2.8 + 1.4), layout='constrained')
    FigureCanvasAgg(figure)
    axes = figure.subplots(len(models), top_k, squeeze=False)
    figure.suptitle(query['id'] + ' — ' + '\n'.join(textwrap.wrap(query['text'], 110)), fontsize=11)
    figure.supxlabel('Raw scores are not comparable across models or scoring methods.', fontsize=8)
    for row_index, model in enumerate(models):
        selected = sorted((row for row in rows if row['model'] == model), key=lambda row: row['rank'])[:top_k]
        for column, axis in enumerate(axes[row_index]):
            axis.set_xticks([]); axis.set_yticks([])
            if column == 0: axis.set_ylabel(REGISTRY[model]['name'], fontsize=10)
            if column >= len(selected): axis.set_visible(False); continue
            row = selected[column]
            image = read_rgb(resolve_image(dataset, row['image_id'])); image.thumbnail((320, 320))
            axis.imshow(image)
            axis.set_title(f'#{row["rank"]} · {row["score"]:.4f}\n{row["image_id"]}', fontsize=7)
    figure.savefig(path, dpi=250, facecolor='white')
    figure.clear()


def export_results(folder, *, dataset, results, queries, annotations, metrics, measurements, failures, figures=True):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / 'results.json', results); write_csv(folder / 'results.csv', results)
    write_json(folder / 'annotations.json', annotations)
    labels = [dict(query_id=query, image_id=image, attribute=attribute, label=label)
              for query, images in annotations.items() for image, attrs in images.items()
              for attribute, label in attrs.items()]
    write_csv(folder / 'annotations.csv', labels)
    write_json(folder / 'metrics.json', metrics)
    write_csv(folder / 'metrics_per_query.csv', [dict(row, at_5=json.dumps(row['at_5']), at_10=json.dumps(row['at_10']))
                                              for row in metrics['per_query']])
    write_json(folder / 'measurements.json', measurements)
    write_json(folder / 'experiment.json', dict(dataset=dataset, queries=queries, models=REGISTRY, failures=failures,
        score_policy='Raw scores are meaningful only within one model/scoring method.',
        results_policy='Human labels only; no claimed retrieval accuracy without relevance labels.'))
    if figures:
        for query in queries:
            selected = [row for row in results if row['query_id'] == query['id']]
            if selected: comparison_figure(dataset, selected, query, folder / (query['id'] + '.png'))
    return folder

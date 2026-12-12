"""Generate the self-contained, 13-section research notebook and GPU service."""
import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]


def bundle():
    files = {'src/__init__.py': b'', 'src/appearance/__init__.py': b''}
    files['src/integrated_prototype/__init__.py']=b''
    files['src/integrated_prototype/resources.py']=(ROOT/'src/integrated_prototype/resources.py').read_bytes()
    for path in (ROOT / 'src/face_retrieval').iterdir():
        if path.suffix in ('.py', '.json') and path.name != 'prepare_colab.py':
            files['src/face_retrieval/' + path.name] = path.read_bytes()
    # Reuse the existing checked Cloudflare/ngrok utility without modifying it.
    files['src/appearance/gpu_tunnel.py'] = (ROOT / 'src/appearance/gpu_tunnel.py').read_bytes()
    files['manifest.json'] = json.dumps({name: hashlib.sha256(data).hexdigest() for name, data in files.items()}, sort_keys=True).encode()
    stream = BytesIO()
    with ZipFile(stream, 'w', ZIP_DEFLATED) as archive:
        for name, data in sorted(files.items()):
            item = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0)); item.compress_type = ZIP_DEFLATED
            archive.writestr(item, data)
    return stream.getvalue()


def build_notebook():
    cells = []
    def add(kind, text):
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code': cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add('markdown', '# 1. Introduction and research question\n\n'
        'Can facial-domain pretraining improve attribute-based retrieval compared with CLIP ViT-B/32? '
        'Compare CLIP, OpenFace-CQUPT FLIP embeddings, FLIP cross-attention and FaRL FaceCLIP. '
        'No training, identity recognition or manipulation integration. No invented measurements.\n\n'
        '**Primary interface: http://localhost:8770**, started locally with `start_retrieval.cmd`. '
        'This notebook hosts GPU models only. Choose a fresh **Python 3.12 GPU runtime** '
        '(Colab runtime version 2026.07). Run all cells, then connect the local UI with the printed URL/code. '
        'The local UI sends the same read-only FFHQ subset to this runtime in bounded resumable batches. '
        'Models load sequentially. Original images are not edited.')
    add('markdown', '## 2. Configuration and dependencies\n\n'
        'Separate from the manipulation/Qwen environment. Keep Colab’s paired CUDA PyTorch/torchvision. '
        'CLIP code and FLIP checkpoint/source are pinned; runtime versions and checkpoint hashes are exported. '
        'Some utility dependency versions are ranges, so this is not a full environment lock. '
        'Installation and GPU model inference have not been claimed as locally tested.')
    packages = [line.strip() for line in (ROOT / 'experiments/face_retrieval/requirements-colab.txt').read_text().splitlines()
                if line.strip() and not line.startswith('#')]
    add('code', 'import sys, subprocess\n'
        "if sys.version_info[:2] != (3, 12):\n    raise RuntimeError('Choose Colab Python 3.12 / runtime version 2026.07 before installing.')\n"
        f'PACKAGES = {packages!r}\n'
        "installation = subprocess.run([sys.executable, '-m', 'pip', 'install', *PACKAGES], capture_output=True, text=True)\n"
        'if installation.returncode:\n    print(installation.stdout); print(installation.stderr)\n'
        "    raise RuntimeError('Dependency installation failed:\\n' + installation.stderr[-10000:])\n"
        'import torch\n'
        "if not torch.cuda.is_available():\n    raise RuntimeError('Select a GPU runtime.')\n"
        'from pathlib import Path\n'
        "WORKSPACE = Path('/content/face_retrieval')\n"
        '# Optional: choose a manually mounted Drive directory for persistent caches.\n'
        'RUN_NOTEBOOK_COMPARISON = False\n'
        'MODELS = ["clip", "flip", "flip_itm", "farl"]\n'
        'BATCH_SIZE = 16\nTOP_K = 10\n'
        "print('GPU:', torch.cuda.get_device_name(0))\n")
    data = bundle(); checksum = hashlib.sha256(data).hexdigest()
    add('code', 'import base64, hashlib, io, json, zipfile\n'
        f'BUNDLE_SHA256 = {checksum!r}\n'
        f'_source = base64.b64decode({base64.b64encode(data).decode()!r})\n'
        'assert hashlib.sha256(_source).hexdigest() == BUNDLE_SHA256\n'
        "SOURCE = Path('/content/retrieval_source') / BUNDLE_SHA256[:12]\nSOURCE.mkdir(parents=True, exist_ok=True)\n"
        'with zipfile.ZipFile(io.BytesIO(_source)) as archive:\n    archive.extractall(SOURCE)\n'
        "for name, expected in json.loads((SOURCE / 'manifest.json').read_text()).items():\n"
        '    assert hashlib.sha256((SOURCE / name).read_bytes()).hexdigest() == expected\n'
        "if 'src' in sys.modules and Path(getattr(sys.modules['src'], '__file__', '') or '.').resolve() != (SOURCE/'src/__init__.py').resolve():\n"
        "    raise RuntimeError('Another project snapshot is loaded. Use a fresh runtime.')\n"
        'if str(SOURCE) not in sys.path:\n    sys.path.insert(0, str(SOURCE))\n'
        "print('Verified source snapshot:', BUNDLE_SHA256)\n")
    add('markdown', '## 3. Dataset loading and inspection\n\n'
        'Load `C:\\Users\\amols\\Documents\\Unikram\\5.Semester\\Advances_Int_Systems\\data` '
        'in the local UI. The currently supplied subset is `05000/` with 1,000 images. '
        'The UI reports invalid files and a content-bound fingerprint. This exact manifest is shared '
        'by all models. No silent sampling. Image paths are configurable. Colab cannot directly read a Windows path.')
    add('code', 'from src.face_retrieval.service import Worker\n'
        "ALLOW_MODEL_DOWNLOAD=False  # Nur bewusst aktivieren, falls passende GPU/RAM vorhanden sind.\n"
        "if 'worker' not in globals():\n    worker = Worker(WORKSPACE,allow_download=ALLOW_MODEL_DOWNLOAD)\n"
        "print('Dataset:', None if worker.engine.dataset is None else worker.engine.dataset['fingerprint'])\n")
    add('markdown', '## 4. Test descriptions\n\nQ01–Q10 are fixed English descriptions with categories and explicit attributes. All models receive exactly the same text.')
    add('code', "from src.face_retrieval.browser import QUERIES\nQUERIES_CONFIG = json.loads(QUERIES.read_text(encoding='utf-8'))\n"
        "for query in QUERIES_CONFIG:\n    print(query['id'], query['category'], query['text'])\n")
    add('markdown', '## 5. Model initialization\n\n'
        'CLIP: official ViT-B/32. FaRL: official ep16 FaceCLIP checkpoint, image AND text weights required. '
        'FLIP: official component classes; every inference weight must match before inference. '
        'The public demo references a missing `FLIP` class, so the adapter builds only published inference components. '
        'No momentum queues, training forward calls or random fallback. Only one encoder is resident on GPU.')
    add('code', 'from src.face_retrieval.models import REGISTRY\nprint(json.dumps(REGISTRY, indent=2))\n')
    add('markdown', '## 6. Image embedding extraction\n\n'
        'Click **Bilder übertragen & indexieren** in the local UI. All readable images are processed '
        'in inference-mode batches. CLIP/FaRL use their official CLIP transform; FLIP uses bicubic '
        '224×224 resizing and official normalization. Model failures are recorded independently.')
    add('code', 'if RUN_NOTEBOOK_COMPARISON:\n'
        "    if worker.engine.dataset is None:\n        raise RuntimeError('Transfer the dataset from the local UI first.')\n"
        '    for model in MODELS:\n'
        '        try:\n            print(model, worker.engine.index(model, batch_size=BATCH_SIZE))\n'
        "        except Exception as error:\n            print('Unavailable:', model, str(error))\n")
    add('markdown', '## 7. Embedding caching\n\n'
        'Indexes live under `WORKSPACE/indexes/<configuration hash>/`. Metadata includes IDs, '
        'dataset fingerprint, exact checkpoint hash, encoder dimension, transform, library versions, '
        'extraction seconds and bytes. Dataset/configuration changes invalidate caches. '
        'Image embeddings are reused between text queries. A Colab reset loses `/content`; '
        'set WORKSPACE to manually mounted persistent storage if needed.')
    add('code', "print('Cache directory:', WORKSPACE / 'indexes')\n")
    add('markdown', '## 8. Text embedding extraction\n\n'
        'CLIP/FaRL tokenize with the official CLIP tokenizer (77-token limit, no silent truncation). '
        'FLIP follows its official evaluation tokenizer policy (65 tokens, truncation). '
        'All feature vectors are normalized. Text encoding is timed separately.')
    add('code', "EXAMPLE = QUERIES_CONFIG[0]\n# worker.engine.activate('clip').encode_text(EXAMPLE['text'])\n")
    add('markdown', '## 9. Similarity calculation and retrieval\n\n'
        'Cosine similarity for CLIP, FaRL and FLIP embeddings. FLIP cross-attention separately '
        'adds the positive ITM logit to cosine on the top 256 candidates, following the published '
        'evaluation code. Reranking is not a full-gallery cross-attention scan. No cross-model score comparison.')
    add('code', 'NOTEBOOK_REPORT = None\n'
        'if RUN_NOTEBOOK_COMPARISON:\n'
        '    NOTEBOOK_REPORT = worker.engine.retrieve(EXAMPLE["text"], MODELS, top_k=TOP_K, query_id=EXAMPLE["id"])\n'
        '    print(json.dumps(NOTEBOOK_REPORT, indent=2))\n')
    add('markdown', '## 10. Side-by-side model comparison\n\n'
        'One row per scoring variant, five equally sized images per row, model/rank/score/ID and original query. '
        'The local UI compares results interactively and exports scientific PNG figures at 250 dpi.')
    add('code', 'from src.face_retrieval.export import comparison_figure\n'
        'if NOTEBOOK_REPORT and NOTEBOOK_REPORT["results"]:\n'
        '    comparison_figure(worker.engine.dataset, NOTEBOOK_REPORT["results"], EXAMPLE, WORKSPACE/"comparison.png")\n')
    add('markdown', '## 11. Quantitative and qualitative evaluation\n\n'
        'Human labels: present/absent/uncertain for each requested attribute. AMR = present / '
        '(present + absent); uncertain and missing excluded and counted separately. Report coverage, '
        'AMR@5/@10, query/category summaries and an unweighted macro mean of labeled queries. '
        'Blind mode randomizes deduplicated query-image pairs and hides rank/score/model association. '
        'No conventional retrieval accuracy without relevance labels. Independent relevance labels '
        'can later be used by `relevance_metrics` for Precision@k/nDCG@k.')
    add('code', 'from src.face_retrieval.evaluation import aggregate\n'
        '# Human annotations can be imported from the local JSON export.\n'
        'ANNOTATIONS_FILE = None\n'
        'if NOTEBOOK_REPORT:\n'
        '    labels = {} if ANNOTATIONS_FILE is None else json.loads(Path(ANNOTATIONS_FILE).read_text())\n'
        '    print(json.dumps(aggregate(NOTEBOOK_REPORT["results"], QUERIES_CONFIG, labels), indent=2))\n')
    add('markdown', '## 12. Interactive retrieval interface\n\n'
        'Start the authenticated service and one temporary tunnel; copy the URL/code into '
        '**http://localhost:8770 → Einrichtung & Colab**. Models remain lazy until indexing. '
        'The independent local UI supports custom text, model selection, top-k, comparisons, '
        'manual annotations and exporting a selected image/path. Use a runtime suitable for '
        'external interactive GPU services; see the [Colab FAQ](https://research.google.com/colaboratory/faq.html).')
    add('code', 'from src.face_retrieval.service import start_service\n'
        "old = globals().get('retrieval_server')\n"
        "if old is not None:\n    if worker.state()['status'] == 'running':\n        raise RuntimeError('Wait for the current job before restarting the service.')\n    old.shutdown(); old.server_close()\n"
        'retrieval_server, worker, retrieval_code = start_service(WORKSPACE, worker=worker)\n'
        "print('Service port:', retrieval_server.server_port)\n")
    add('code', 'from src.appearance.gpu_tunnel import start_tunnel, start_ngrok\n'
        "TUNNEL_PROVIDER = 'cloudflare'\n"
        "old = globals().get('retrieval_tunnel')\nif old is not None:\n    old.stop()\n"
        "if TUNNEL_PROVIDER == 'cloudflare':\n    retrieval_tunnel = start_tunnel(retrieval_server.server_port, WORKSPACE/'tunnel')\n"
        "elif TUNNEL_PROVIDER == 'ngrok':\n"
        "    import getpass\n    subprocess.run([sys.executable, '-m', 'pip', 'install', 'pyngrok==9.1.5'], check=True)\n"
        "    secret = getpass.getpass('Personal ngrok authtoken: ')\n"
        "    try:\n        retrieval_tunnel = start_ngrok(retrieval_server.server_port, WORKSPACE/'ngrok', secret)\n"
        "    finally:\n        del secret\n"
        "else:\n    raise ValueError('Choose cloudflare or ngrok.')\n"
        "print('Dienst-Adresse:', retrieval_tunnel.url)\nprint('Verbindungscode:', retrieval_code)\n")
    add('markdown', '## 13. Results export and limitations\n\n'
        'Local **Ergebnisse exportieren** creates CSV/JSON retrieval tables, attribute labels, metrics, '
        'measurements, configuration and comparison figures. Dataset and checkpoints are never committed. '
        'Indexing speed, text encoding, cosine search and reranking are separate measurements; '
        'GPU load and network time are not retrieval latency. Exported measurements include index bytes.\n\n'
        '**Open limitations:** no actual Colab GPU run or new model-quality results yet. '
        'FLIP’s public inference stack is old and requires the isolated pinned dependency set; '
        'unsupported/missing weights fail closed. FaRL is ViT-B/16 while baseline CLIP is ViT-B/32, '
        'so architectural and training differences are confounded. Human annotation coverage may be '
        'partial; missing labels are not negative labels. No identity matching, training, or automatic '
        'handoff to the manipulation pipeline. Scientific conclusions require actual runs and human labels.')
    return dict(cells=cells, nbformat=4, nbformat_minor=4, metadata=dict(
        kernelspec=dict(display_name='Python 3', language='python', name='python3'),
        language_info=dict(name='python'), colab=dict(name='face_retrieval_experiments.ipynb')))


def main():
    target = ROOT / 'notebooks/face_retrieval_experiments.ipynb'
    target.write_text(json.dumps(build_notebook(), ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    print(target)


if __name__ == '__main__': main()

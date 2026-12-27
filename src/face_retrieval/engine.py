"""One active GPU model, persistent image indexes and independently timed queries."""
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from .dataset import read_rgb, resolve_image, signature
from .models import REGISTRY, load_encoder, normalize, release, sha256_file


def sync():
    import torch
    if torch.cuda.is_available(): torch.cuda.synchronize()


class RetrievalEngine:
    def __init__(self, workspace, *, device='cuda', factory=load_encoder):
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.device, self.factory = device, factory
        self.encoder = None
        self.active = None
        self.dataset = None
        self.indexes = {}
        self.failures = {}

    def activate(self, name):
        base = 'flip' if name == 'flip_itm' else name
        if base not in ('clip', 'flip', 'farl'): raise ValueError('Unbekanntes Modell.')
        if self.active != base:
            if self.encoder is not None:
                old = self.encoder
                self.encoder = None; self.active = None
                release(old); del old
                # Empty again after the last tensor reference is dropped.
                import gc; gc.collect()
                import torch
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            started = time.perf_counter()
            encoder = self.factory(base, self.workspace / 'models', self.device)
            self.encoder, self.active = encoder, base
            self.load_seconds = time.perf_counter() - started
        return self.encoder

    def index(self, name, *, batch_size=16, progress=lambda message: None):
        if self.dataset is None: raise ValueError('Zuerst den gemeinsamen Bildbestand übertragen.')
        if type(batch_size) is not int or not 1 <= batch_size <= 64: raise ValueError('Batchgröße 1 bis 64 verwenden.')
        encoder = self.activate(name)
        metadata = deepcopy(encoder.metadata)
        metadata['device'] = self.device
        import torch, importlib.metadata
        metadata['torch_version'] = torch.__version__
        metadata['numpy_version'] = np.__version__
        import platform
        metadata['python_version'] = platform.python_version()
        metadata['hardware'] = torch.cuda.get_device_name(0) if self.device.startswith('cuda') and torch.cuda.is_available() else 'CPU'
        metadata['cuda_version'] = torch.version.cuda
        metadata['inference_dtype'] = 'float32'
        for dependency in ('torchvision', 'transformers', 'timm', 'Pillow'):
            try: metadata[dependency + '_version'] = importlib.metadata.version(dependency)
            except importlib.metadata.PackageNotFoundError: pass
        expected = dict(schema_version=1, dataset_fingerprint=self.dataset['fingerprint'], model=metadata)
        folder = self.workspace / 'indexes' / signature(expected)
        folder.mkdir(parents=True, exist_ok=True)
        manifest_path, arrays_path = folder / 'manifest.json', folder / 'embeddings.npz'
        if manifest_path.is_file() and arrays_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text())
                if not isinstance(manifest, dict): manifest = {}
            except (OSError, ValueError):
                manifest = {}
            if manifest.get('configuration') == expected and manifest.get('embeddings_sha256') == sha256_file(arrays_path):
                with np.load(arrays_path, allow_pickle=False) as arrays:
                    ids, vectors = arrays['ids'].tolist(), arrays['embeddings'].copy()
                if ids == [item['id'] for item in self.dataset['images']] and vectors.shape == (len(ids), metadata['embedding_dimension']):
                    vectors = normalize(vectors)
                    result = dict(ids=ids, embeddings=vectors, metadata=manifest, cache_hit=True)
                    self.indexes[self.active] = result
                    return {key: value for key, value in result.items() if key != 'embeddings'}
        started = time.perf_counter(); vectors = []
        records = self.dataset['images']
        for offset in range(0, len(records), batch_size):
            progress(f'{REGISTRY[name]["name"]}: {min(offset + batch_size, len(records))}/{len(records)} Bilder')
            batch = [read_rgb(resolve_image(self.dataset, item['id'])) for item in records[offset:offset + batch_size]]
            vectors.append(encoder.encode_images(batch))
        sync()
        vectors = normalize(np.concatenate(vectors))
        if vectors.shape != (len(records), metadata['embedding_dimension']):
            raise ValueError('Encoder lieferte eine unerwartete Embeddingform.')
        seconds = time.perf_counter() - started
        ids = [item['id'] for item in records]
        temporary = folder / 'embeddings.tmp.npz'
        np.savez(temporary, ids=np.asarray(ids), embeddings=vectors)
        temporary.replace(arrays_path)
        manifest = dict(configuration=expected, extraction_seconds=seconds, embedding_bytes=vectors.nbytes,
                        storage_bytes=arrays_path.stat().st_size, model_load_seconds=self.load_seconds,
                        count=len(ids), dimension=vectors.shape[1], batch_size=batch_size,
                        embeddings_sha256=sha256_file(arrays_path))
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        self.indexes[self.active] = dict(ids=ids, embeddings=vectors, metadata=manifest, cache_hit=False)
        return dict(ids=ids, metadata=manifest, cache_hit=False)

    def retrieve(self, text, models, *, top_k=10, query_id='custom', progress=lambda message: None):
        if not isinstance(text, str) or not text.strip() or len(text) > 4000:
            raise ValueError('Eine Beschreibung mit 1 bis 4000 Zeichen angeben.')
        if type(top_k) is not int or not 1 <= top_k <= 100: raise ValueError('Top-k muss zwischen 1 und 100 liegen.')
        if not models or any(name not in REGISTRY for name in models): raise ValueError('Verfügbare Modelle auswählen.')
        rows, measurements, errors = [], [], {}
        # Preserve user model order while reusing the FLIP encoder for both scoring variants.
        ordered = sorted(dict.fromkeys(models), key=lambda name: {'clip': 0, 'flip': 1, 'flip_itm': 2, 'farl': 3}[name])
        for name in ordered:
            try:
                encoder = self.activate(name)
                base = 'flip' if name == 'flip_itm' else name
                # index() validates/reuses the content/configuration-bound disk cache.
                self.index(name, progress=progress)
                index = self.indexes[base]
                sync(); started = time.perf_counter()
                text_vector = encoder.encode_text(text)
                sync(); text_seconds = time.perf_counter() - started
                started = time.perf_counter()
                scores = (index['embeddings'] @ text_vector[0]).astype(float)
                order = np.argsort(-scores, kind='stable')
                cosine_seconds = time.perf_counter() - started
                rerank_seconds = 0.
                if name == 'flip_itm':
                    started = time.perf_counter()
                    candidates = order[:min(256, len(order))]
                    rescored = np.full(len(scores), -np.inf)
                    for offset in range(0, len(candidates), 16):
                        selected = candidates[offset:offset + 16]
                        images = [read_rgb(resolve_image(self.dataset, index['ids'][int(i)])) for i in selected]
                        logits = np.asarray(encoder.rerank(text, images))
                        if logits.shape != (len(selected),) or not np.isfinite(logits).all():
                            raise ValueError('Ungültige Cross-Attention-Scores.')
                        rescored[selected] = scores[selected] + logits
                    scores = rescored
                    order = np.argsort(-scores, kind='stable')
                    sync(); rerank_seconds = time.perf_counter() - started
                for rank, position in enumerate(order[:min(top_k, len(order))], 1):
                    rows.append(dict(query_id=query_id, query=text, model=name, image_id=index['ids'][int(position)],
                        rank=rank, score=float(scores[position]), scoring='cosine+itm_logit' if name == 'flip_itm' else 'cosine'))
                measurements.append(dict(query_id=query_id, model=name, text_encoding_seconds=text_seconds,
                    cosine_search_seconds=cosine_seconds, rerank_seconds=rerank_seconds,
                    retrieval_seconds=cosine_seconds + rerank_seconds, online_total_seconds=text_seconds + cosine_seconds + rerank_seconds,
                    cache_hit=index['cache_hit'], index=index['metadata']))
            except Exception as error:
                errors[name] = str(error)
                self.failures[name] = str(error)
        return dict(results=rows, measurements=measurements, failures=errors,
                    dataset_fingerprint=self.dataset['fingerprint'] if self.dataset else None)

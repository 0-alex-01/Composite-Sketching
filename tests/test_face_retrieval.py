"""Synthetic retrieval contracts; these tests do NOT claim pretrained model execution."""
from io import BytesIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.face_retrieval.dataset import discover, resolve_image
from src.face_retrieval.engine import RetrievalEngine
from src.face_retrieval.models import normalize, require_weights
from src.face_retrieval.evaluation import tasks, aggregate, relevance_metrics
from src.face_retrieval.export import comparison_figure, export_results


class FakeEncoder:
    def __init__(self, name):
        self.metadata = dict(name=name, embedding_dimension=3, checkpoint='controlled-test-double', preprocessing='RGB mean')
        self.model = Mock()
        self.image_calls = 0
        self.reranked_images = 0

    def encode_images(self, images):
        self.image_calls += 1
        return normalize([np.asarray(image).mean(axis=(0, 1)) for image in images])

    def encode_text(self, text):
        return normalize([[1, 0, 0]])

    def rerank(self, text, images):
        self.reranked_images += len(images)
        return np.asarray([float(np.asarray(image)[0, 0, 1]) / 20 for image in images])


def images(root):
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    for name, color in [('a.png', (220, 10, 10)), ('b.png', (20, 220, 10)), ('c.png', (10, 20, 220))]:
        Image.new('RGB', (40, 40), color).save(root / name)
    return discover(root, expected=3)


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.dataset = images(self.root / 'images')
        self.created = []
        def factory(name, *_):
            encoder = FakeEncoder(name); self.created.append(encoder); return encoder
        self.engine = RetrievalEngine(self.root / 'cache', device='cpu', factory=factory)
        self.engine.dataset = self.dataset

    def test_inventory_stability_corruption_and_invalidation(self):
        again = discover(self.root / 'images', expected=3)
        self.assertEqual(self.dataset['fingerprint'], again['fingerprint'])
        (self.root / 'images/broken.png').write_text('not a PNG')
        invalid = discover(self.root / 'images', expected=3)
        self.assertEqual(len(invalid['invalid']), 1)
        self.assertEqual(len(invalid['images']), 3)
        Image.new('RGB', (40, 40), 'white').save(self.root / 'images/a.png')
        changed = discover(self.root / 'images', expected=3)
        self.assertNotEqual(changed['fingerprint'], self.dataset['fingerprint'])
        self.assertEqual(changed['images'][0]['id'], self.dataset['images'][0]['id'])
        with self.assertRaises(ValueError): resolve_image(self.dataset, '../outside')

    def test_embeddings_reused_for_queries_and_corrupt_cache_rebuilt(self):
        first = self.engine.index('clip', batch_size=2)
        self.assertFalse(first['cache_hit']); self.assertEqual(self.created[0].image_calls, 2)
        second = self.engine.index('clip', batch_size=2)
        self.assertTrue(second['cache_hit']); self.assertEqual(self.created[0].image_calls, 2)
        response = self.engine.retrieve('a red face', ['clip'], query_id='Q01')
        self.assertEqual(response['results'][0]['image_id'], self.dataset['images'][0]['id'])
        self.assertEqual(self.created[0].image_calls, 2)
        self.assertGreaterEqual(response['measurements'][0]['text_encoding_seconds'], 0)
        cache = next((self.root / 'cache/indexes').rglob('embeddings.npz'))
        cache.write_bytes(b'corrupted')
        self.assertFalse(self.engine.index('clip')['cache_hit'])
        self.assertGreater(self.created[0].image_calls, 2)

    def test_sequential_models_and_separate_flip_scoring(self):
        result = self.engine.retrieve('a face', ['clip', 'flip', 'flip_itm', 'farl'], top_k=3, query_id='Q01')
        self.assertFalse(result['failures'])
        self.assertEqual([encoder.metadata['name'] for encoder in self.created], ['clip', 'flip', 'farl'])
        self.created[0].model.to.assert_called_with('cpu')
        embedding = next(row for row in result['results'] if row['model'] == 'flip' and row['rank'] == 1)
        reranked = next(row for row in result['results'] if row['model'] == 'flip_itm' and row['rank'] == 1)
        self.assertNotEqual(embedding['image_id'], reranked['image_id'])
        self.assertEqual(reranked['scoring'], 'cosine+itm_logit')

    def test_failure_does_not_fabricate_rows_or_block_other_models(self):
        def factory(name, *_):
            if name == 'flip': raise RuntimeError('Checkpoint incomplete')
            return FakeEncoder(name)
        self.engine.factory = factory
        result = self.engine.retrieve('a face', ['clip', 'flip', 'farl'])
        self.assertIn('flip', result['failures'])
        self.assertEqual({row['model'] for row in result['results']}, {'clip', 'farl'})

    def test_flip_reranking_is_limited_to_official_candidate_pool(self):
        folder = self.root / 'larger'; folder.mkdir()
        for index in range(300):
            Image.new('RGB', (8, 8), (80, 40, 20)).save(folder / f'{index:04}.png')
        self.engine.dataset = discover(folder, expected=300)
        result = self.engine.retrieve('a face', ['flip_itm'], top_k=10)
        self.assertFalse(result['failures'])
        self.assertEqual(len(result['results']), 10)
        self.assertEqual(self.created[0].reranked_images, 256)

    def test_weights_and_vectors_fail_closed(self):
        import torch
        model = torch.nn.Linear(3, 2)
        with self.assertRaises(ValueError): require_weights(model, {'weight': torch.zeros((2, 3))})
        require_weights(model, dict(model.state_dict(), unrelated_pretraining=torch.zeros(1)))
        with self.assertRaises(ValueError): normalize([[0, 0]])
        with self.assertRaises(ValueError): normalize([[float('nan'), 1]])

    def test_manual_evaluation_deduplicates_and_reports_coverage(self):
        queries = [dict(id='Q01', category='shape', text='a face', attributes=['wide nose', 'full lips'])]
        rows = [dict(model=model, query_id='Q01', image_id='one', rank=1, score=.5) for model in ('clip', 'flip')]
        self.assertEqual(len(tasks(rows, queries)), 1)
        self.assertNotIn('model', tasks(rows, queries)[0])
        labels = {'Q01': {'one': {'wide nose': 'present', 'full lips': 'uncertain'}}}
        metrics = aggregate(rows, queries, labels)
        self.assertEqual(metrics['overall'][0]['macro_at_5'], 1)
        self.assertEqual(metrics['overall'][0]['uncertain'], 1)
        self.assertIsNone(aggregate(rows, queries, {})['overall'][0]['macro_attribute_match_rate'])
        uncertain = {'Q01': {'one': {'wide nose': 'uncertain', 'full lips': 'uncertain'}}}
        self.assertIsNone(aggregate(rows, queries, uncertain)['overall'][0]['macro_at_10'])
        self.assertIsNone(relevance_metrics(rows[:1], {})['ndcg_at_k'])
        self.assertEqual(relevance_metrics(rows[:1], {'one': 2})['ndcg_at_k'], 1)

    def test_real_figure_and_exports_with_controlled_rankings(self):
        query = dict(id='Q01', category='test', text='A test description.', attributes=['red'])
        result = self.engine.retrieve(query['text'], ['clip'], top_k=3, query_id='Q01')
        folder = self.root / 'export'
        export_results(folder, dataset=self.dataset, results=result['results'], queries=[query], annotations={},
            metrics=aggregate(result['results'], [query], {}), measurements=result['measurements'], failures={})
        self.assertTrue((folder / 'Q01.png').is_file())
        self.assertTrue((folder / 'results.csv').is_file())
        with Image.open(folder / 'Q01.png') as figure: self.assertGreater(figure.width, 1000)
        self.assertIn('checkpoint', json.loads((folder / 'measurements.json').read_text())[0]['index']['configuration']['model'])


if __name__ == '__main__': unittest.main()

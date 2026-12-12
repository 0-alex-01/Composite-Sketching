import unittest
from evaluation.scripts.retrieval_evaluation import metrics,attribute_average,rerank


class EvaluationTests(unittest.TestCase):
    def test_missing_relevance_never_becomes_irrelevance(self):
        rows=[dict(id=str(i),rank=i+1) for i in range(5)]
        partial=metrics(rows,{'0':3})
        self.assertEqual(partial['precision_at_1'],1.);self.assertIsNone(partial['precision_at_5']);self.assertIsNone(partial['ndcg_at_5'])
        labels={str(i):3-i if i<4 else 0 for i in range(5)}
        complete=metrics(rows,labels,gallery_count=5,complete_collection=True)
        self.assertAlmostEqual(complete['ndcg_at_5'],1.)
        self.assertEqual(complete['precision_at_5'],.6)
        self.assertIsNone(metrics(rows,labels)['ndcg_at_5'])
        self.assertEqual(attribute_average(['fulfilled','partial','absent','uncertain'])['mean'],.5)
    def test_reranking_uses_only_explicit_targets(self):
        rows=[dict(id='a',rank=1),dict(id='b',rank=2)]
        quality={'a':dict(nose_width=.1),'b':dict(nose_width=.3)}
        self.assertEqual(rerank(rows,quality,{}),rows)
        self.assertEqual(rerank(rows,quality,{'nose_width':'increase'},weight=1)[0]['id'],'b')
        with self.assertRaises(ValueError):rerank(rows,quality,{'inferred_age':'increase'})

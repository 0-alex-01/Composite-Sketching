"""Hand-checkable partial-review metrics without model inference or images."""
from copy import deepcopy
import unittest

from evaluation.scripts.poster_review import calculate_metrics


class PosterMetricTests(unittest.TestCase):
    def setUp(self):
        self.queries=[dict(id=qid,attributes=[dict(id='a',label='Attribut')]) for qid in ('P01','P02','P03')]
        self.results=[];self.key={};self.labels={}
        for model in ('A','B'):
            for qid in ('P01','P02','P03'):
                rows=[]
                for rank in range(1,6):
                    task=f'{model}-{qid}-{rank}'
                    self.key[task]=dict(prompt_id=qid,image_id=task)
                    self.labels[task]=dict(attributes={},usable=None,reasons=[])
                    rows.append(dict(image_id=task,rank=rank))
                self.results.append(dict(model=model,query_id=qid,rows=rows,seconds=.01))

    def measure(self,models=('A','B')):
        return calculate_metrics(self.results,self.queries,self.key,self.labels,list(models))

    def test_partial_prompts_keep_denominators_and_bound_unknown_images(self):
        values={('A','P01'):[True,False,None,None,False],('B','P01'):[False,False,False,None,None],
                ('A','P02'):[False]*5,('B','P02'):[True]*5}
        for (model,qid),decisions in values.items():
            for rank,value in enumerate(decisions,1):
                self.labels[f'{model}-{qid}-{rank}'].update(usable=value,attributes={'a':'erfüllt'})
        for model,rank in [('A',3),('B',4)]:
            self.labels[f'{model}-P01-{rank}']['uncertainties']=[dict(field='usable',attribute_id='a',attribute_label='Attribut',original_value='unsicher')]
        self.labels['A-P01-4']['attributes']={}
        before=deepcopy(self.labels);metrics=self.measure()
        self.assertEqual(metrics['common_prompts'],['P01','P02'])
        self.assertEqual(metrics['fully_rated_common_prompts'],['P02'])
        self.assertEqual(metrics['pending']['P03'],['A','B'])
        a,b=metrics['models']
        self.assertEqual((a['hit_at_5'],a['hit_at_5_upper']),(.5,.5))
        self.assertEqual((a['precision_at_5'],a['precision_at_5_upper']),(.1,.3))
        self.assertEqual((b['hit_at_5'],b['hit_at_5_upper']),(.5,1.))
        self.assertEqual((b['precision_at_5'],b['precision_at_5_upper']),(.5,.7))
        self.assertEqual((a['success_at_5_min_2'],a['success_at_5_min_2_upper']),(0.,.5))
        self.assertEqual((a['success_at_5_min_3'],a['success_at_5_min_3_upper']),(0.,.5))
        self.assertEqual((b['success_at_5_min_2'],b['success_at_5_min_2_upper']),(.5,1.))
        self.assertEqual((b['success_at_5_min_3'],b['success_at_5_min_3_upper']),(.5,.5))
        for row in (a,b):
            self.assertEqual(row['prompts'],2)
            self.assertEqual((row['uncertain_usable_top5'],row['missing_usable_top5']),(1,1))
        attribute=next(r for r in metrics['attributes'] if r['model']=='A' and r['prompt_id']=='P01')
        self.assertEqual((attribute['mean'],attribute['assessable'],attribute['missing']),(1.,4,1))
        self.assertEqual(before,self.labels)

    def test_multiple_choice_success_distinguishes_equal_hit_and_precision(self):
        # A offers 5 and 1 usable images; B offers 3 and 3. Both have Hit@5=1
        # and P@5=.6, but only B consistently provides multiple usable choices.
        for model,counts in [('A',[5,1]),('B',[3,3])]:
            for qid,count in zip(('P01','P02'),counts):
                for rank in range(1,6):self.labels[f'{model}-{qid}-{rank}']['usable']=rank<=count
        metrics=self.measure();a,b=metrics['models']
        for row in (a,b):
            self.assertEqual(row['hit_at_5'],1.)
            self.assertEqual(row['precision_at_5'],.6)
        self.assertEqual((a['success_at_5_min_2'],a['success_at_5_min_3']),(.5,.5))
        self.assertEqual((b['success_at_5_min_2'],b['success_at_5_min_3']),(1.,1.))
        records={(r['model'],r['min_usable']):r for r in metrics['success_thresholds']}
        self.assertEqual(records[('A',2)]['confirmed_successful_prompts'],1)
        self.assertEqual(records[('B',3)]['confirmed_successful_prompts'],2)
        self.assertEqual(records[('A',1)]['confirmed_rate'],a['hit_at_5'])

    def test_only_uncertain_reviews_count_but_empty_or_note_only_prompts_do_not(self):
        for model in ('A','B'):
            self.labels[f'{model}-P01-1']['uncertainties']=[dict(field='usable',attribute_id='a',attribute_label='Attribut',original_value='unsicher')]
            self.labels[f'{model}-P02-1']['reasons']=['Nur eine Notiz']
        metrics=self.measure()
        self.assertEqual(metrics['common_prompts'],['P01'])
        self.assertEqual(metrics['fully_rated_common_prompts'],[])
        for row in metrics['models']:
            self.assertEqual((row['hit_at_5'],row['hit_at_5_upper']),(0.,1.))
            self.assertEqual((row['precision_at_5'],row['precision_at_5_upper']),(0.,1.))
            self.assertEqual((row['uncertain_usable_top5'],row['missing_usable_top5']),(1,4))
            for minimum in (2,3):
                self.assertEqual((row[f'success_at_5_min_{minimum}'],row[f'success_at_5_min_{minimum}_upper']),(0.,1.))

    def test_missing_model_results_or_entirely_unreviewed_model_block_common_prompt(self):
        self.labels['A-P01-1'].update(usable=True)
        self.assertEqual(self.measure()['common_prompts'],[])
        self.labels['B-P01-1'].update(usable=False)
        self.assertEqual(self.measure()['common_prompts'],['P01'])
        self.results[3]['rows'].pop()
        self.assertEqual(self.measure()['common_prompts'],[])
        self.assertEqual(self.measure(['A'])['common_prompts'],['P01'])
        self.assertEqual(self.measure(['A','MISSING'])['common_prompts'],[])

    def test_uncertain_and_nb_attributes_do_not_exclude_a_reviewed_prompt(self):
        for model in ('A','B'):
            for rank in range(1,6):
                self.labels[f'{model}-P01-{rank}'].update(usable=True,attributes={'a':'teilweise erfüllt'})
        self.labels['A-P01-1']['attributes']={}
        self.labels['A-P01-1']['uncertainties']=[dict(field='rating',attribute_id='a',attribute_label='Attribut',original_value='unsicher')]
        self.labels['A-P01-2']['attributes']['a']='nicht beurteilbar'
        metrics=self.measure();self.assertEqual(metrics['common_prompts'],['P01'])
        attribute=next(r for r in metrics['attributes'] if r['model']=='A')
        self.assertEqual(attribute['mean'],.5)
        self.assertEqual((attribute['assessable'],attribute['not_assessable'],attribute['missing'],attribute['uncertain']),(3,1,1,1))
        for row in metrics['models']:
            self.assertEqual((row['precision_at_5'],row['precision_at_5_upper']),(1.,1.))


if __name__=='__main__':unittest.main()

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.integrated_prototype.session import IntegratedSession
from src.integrated_prototype.language import GermanInterpreter,clarification
from src.integrated_prototype.dialogue_policy import capability_help,scope_issue,edit_feedback,request_clauses
from tests.test_integrated_prototype import decision


class DialogueFeedbackTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory();self.addCleanup(temporary.cleanup)
        self.session=IntegratedSession(Path(temporary.name))
        stream=BytesIO();Image.new('RGB',(180,180),'gray').save(stream,format='PNG')
        self.session.load(stream.getvalue())
        self.engine=Mock();self.session.engine=self.engine

    def reply(self,*answers):
        self.engine.interpret.side_effect=[(answer,dict(raw='controlled model answer')) for answer in answers]

    def test_jaw_and_face_help_are_concrete_and_do_not_invoke_or_execute_model(self):
        before=self.session.current.tobytes()
        self.session.interpret('Was kann ich am Kiefer ändern?')
        text=self.session.dialogue[-1]['content']
        self.assertIn('kantiger',text);self.assertIn('schmaler',text)
        self.assertIn('einzelne',text)
        self.session.interpret('Was kann ich konkret am Gesicht verändern?')
        text=self.session.dialogue[-1]['content']
        for word in ('Kiefer','Kinn','Wangen','Stirn','spitzer','höher'):self.assertIn(word,text)
        self.engine.interpret.assert_not_called()
        self.assertEqual(self.session.cursor,0);self.assertEqual(before,self.session.current.tobytes())

    def test_wrong_jaw_action_for_pointed_chin_is_retried_and_never_prepared(self):
        wrong=decision(region='face',operation='jaw_width',intensity='strong')
        correct=decision(region='face',operation='chin_roundness')
        self.reply(wrong,correct)
        self.session.interpret('Ihr Kinn war spitzer')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertEqual(self.engine.interpret.call_count,2)
        self.assertEqual(self.session.last_details['scope_check']['first']['decision'],wrong)
        self.assertEqual(self.session.cursor,0)

    def test_repeated_wrong_chin_action_results_in_clarification_without_pixel_change(self):
        wrong=decision(region='face',operation='jaw_width',intensity='strong')
        before=self.session.current.tobytes();self.reply(wrong,wrong)
        plan=self.session.interpret('Das ganze Kinn spitzer')
        self.assertFalse(plan['executable']);self.assertIsNone(self.session.pending)
        self.assertEqual(before,self.session.current.tobytes());self.assertEqual(self.session.cursor,0)
        self.assertTrue(self.session.last_details['scope_check']['rejected'])

    def test_unnecessary_jaw_side_question_is_retried_with_original_request(self):
        bad=clarification('Welcher Kiefer, links oder rechts?','ambiguous_side')
        correct=decision(region='face',operation='jaw_width',intensity='strong')
        self.reply(bad,correct)
        self.session.interpret('Ihr Kiefer war deutlich schmaler')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertIsNone(self.session.question)

    def test_unilateral_jaw_must_not_silently_change_both_sides(self):
        wrong=decision(region='face',operation='jaw_width')
        self.reply(wrong,wrong)
        plan=self.session.interpret('Nur die rechte Kieferseite schmaler')
        self.assertFalse(plan['executable']);self.assertIsNone(self.session.pending)
        self.assertEqual(plan['decision']['reason'],'unsupported')
        self.assertIn('einzelne Seite',self.session.dialogue[-1]['content'])

    def test_both_lips_does_not_resolve_horizontal_vs_vertical_ambiguity(self):
        question=clarification('Meinst du dünnere Lippen oder einen schmaleren Mund?')
        wrong=decision(region='mouth',operation='width')
        self.reply(question,wrong,question)
        self.session.interpret('Die Lippen sind schmaler')
        plan=self.session.interpret('beide Lippen')
        self.assertFalse(plan['executable']);self.assertIsNone(self.session.pending)
        self.assertIn('dünnere Lippen',self.session.dialogue[-1]['content'])
        self.assertNotIn('Rückfrage:',self.session.question[0])

    def test_explicit_confirmation_can_authorize_both_sides_after_unilateral_rejection(self):
        value=decision(region='face',operation='jaw_width')
        self.reply(value,value,value)
        self.session.interpret('Nur die rechte Kieferseite schmaler')
        self.assertIsNone(self.session.pending)
        self.session.interpret('Ja bitte')
        self.assertEqual(self.session.pending['plan']['decision'],value)

    def test_thickness_followup_retains_original_direction_without_jaw_context(self):
        question=clarification('Meinst du die Dicke oder Breite der Oberlippe?')
        correct=decision(region='upper_lip',operation='upper_thickness')
        self.reply(question,correct)
        self.session.interpret('Die Oberlippe schmaler')
        self.session.interpret('Ich meinte die Dicke.')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertIn('Ursprünglicher Wunsch: Die Oberlippe schmaler',self.engine.interpret.call_args.args[0])

    def test_new_explicit_feature_replaces_pending_question(self):
        self.session.question=('Die Lippen schmaler','Dicke oder Breite?')
        correct=decision(region='face',operation='chin_roundness')
        self.reply(correct)
        self.session.interpret('Ihr Kinn war spitzer')
        self.assertNotIn('Die Lippen schmaler',self.engine.interpret.call_args.args[0])
        self.assertEqual(self.session.pending['plan']['decision'],correct)

    def test_plural_eyes_does_not_require_side_but_singular_still_can(self):
        question=clarification('Welches Auge, links oder rechts?','ambiguous_side')
        correct=decision(region='eyes',operation='size',direction='increase')
        self.reply(question,correct)
        self.session.interpret('Die Augen waren größer')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertIsNone(scope_issue('Ein Auge größer',question))

    def test_explicit_vertical_lip_and_eyebrow_axes_in_local_controls(self):
        interpreter=GermanInterpreter()
        for text,region,operation in [('Die Oberlippe war vertikal gesehen schmaler','upper_lip','upper_thickness'),
                ('Beide Lippen dünner','lips','thickness'),('Die Augenbrauen waren dünner','eyebrows','height'),
                ('Beide Augenbrauen kürzer','eyebrows','width')]:
            with self.subTest(text=text):
                value,_=interpreter.interpret(text)
                self.assertEqual(value['action']['region'],region)
                self.assertEqual(value['action']['operation'],operation)
                self.assertEqual(value['action']['direction'],'decrease')
        value,_=interpreter.interpret('Beide Augenbrauen deutlich schmaler')
        self.assertEqual(value['status'],'clarify');self.assertIn('kürzere',value['question'])

    def test_feedback_names_chin_instead_of_jaw_and_retains_meaningful_limit_notice(self):
        action=decision(region='face',operation='chin_roundness')['action']
        message=edit_feedback(action,dict(metrics={'motion_scale':.97}))
        self.assertIn('Kinn',message);self.assertIn('spitzer',message)
        self.assertNotIn('Kiefer',message);self.assertNotIn('Regler',message)
        self.assertNotIn('97%',message)
        self.assertIn('begrenzt',edit_feedback(action,dict(metrics={'motion_scale':.69})))

    def test_pointed_chin_moves_chin_knots_without_moving_jaw_corners(self):
        from src.warping.face.shapes import target_shape
        from src.warping.face.parameters import FaceParameters
        from src.experimental_lab.geometry import face_regions
        from tests.test_masterprompt_completion import mesh
        region=face_regions(mesh(),(300,300))[0]['face']
        original=np.asarray(region['points'])
        changed=target_shape(region,FaceParameters(chin_roundness=-.02),'face')
        np.testing.assert_array_equal(changed[[4,8]],original[[4,8]])
        self.assertGreater(float(np.linalg.norm(changed[[5,6,7]]-original[[5,6,7]])),0)

    def test_new_complete_nose_wish_replaces_stale_question_even_in_same_region(self):
        self.session.question=('Die Nasenspitze ist deutlich flacher','Flacher oder kürzer?')
        correct=decision(region='nose',operation='alar_width',direction='increase',intensity='strong')
        self.reply(correct)
        self.session.interpret('Die Nasenflügel sind deutlich breiter')
        self.assertEqual(self.engine.interpret.call_args.args[0],'Die Nasenflügel sind deutlich breiter')
        self.assertEqual(self.session.pending['plan']['decision'],correct)

    def test_complete_restatement_replaces_same_subfeature_question(self):
        self.session.question=('Die Nasenspitze flacher','Flacher oder kürzer?')
        correct=decision(region='nose',operation='tip_width',direction='increase')
        self.reply(correct)
        self.session.interpret('Die Nasenspitze breiter')
        self.assertNotIn('flacher',self.engine.interpret.call_args.args[0])
        self.assertEqual(self.session.pending['plan']['decision'],correct)

    def test_upper_lip_answer_preserves_original_cupid_direction_and_intensity(self):
        self.session.question=('Der Amorbogen ist mittel höher','Oberlippe oder Unterlippe?')
        correct=decision(region='upper_lip',operation='cupid_lift',direction='increase',intensity='medium')
        self.reply(correct)
        self.session.interpret('Der Oberlippe')
        request=self.engine.interpret.call_args.args[0]
        self.assertIn('Ursprünglicher Wunsch: Der Amorbogen ist mittel höher',request)
        self.assertIn('Antwort: Der Oberlippe',request)
        self.assertEqual(self.session.pending['plan']['decision'],correct)

    def test_individual_lip_answer_keeps_unresolved_original_axis(self):
        self.session.question=('Die Lippen schmaler','Oberlippe oder Unterlippe?')
        question=clarification('Meinst du dünnere Lippen oder einen schmaleren Mund?')
        self.reply(question)
        self.session.interpret('Die Oberlippe')
        self.assertIn('Die Lippen schmaler',self.engine.interpret.call_args.args[0])
        self.assertIsNone(self.session.pending)

    def test_preservation_constraints_and_coordinated_nouns_are_not_split(self):
        texts=['Die Person hat lockige Haare und die Farbe bleibt gleich.',
            'Die Haare lockig und nicht die Farbe ändern.',
            'Die Nasenflügel und Nasenspitze mittel breiter machen']
        for text in texts:self.assertEqual(request_clauses(text),[text])
        self.assertEqual(request_clauses('Die Nase schmaler und die Augen größer'),
            ['Die Nase schmaler','die Augen größer'])

    def test_curly_hair_with_unchanged_color_reaches_one_reviewed_inpaint_plan(self):
        correct=decision(tool='inpaint',region='hair',operation='restyle',style='curly',color='current')
        self.session.tools.mask=Mock(return_value=Image.new('L',(180,180),255))
        self.reply(correct)
        text='Die Person hat lockige Haare und die Farbe bleibt gleich.'
        self.session.interpret(text)
        self.assertEqual(self.engine.interpret.call_args.args[0],text)
        self.assertEqual(self.engine.interpret.call_count,1)
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertFalse(self.session.queued)
        self.assertEqual(self.session.cursor,0)  # Mask review remains mandatory.

    def test_explicit_preserved_hair_color_rejects_an_invented_target_shade(self):
        wrong=decision(tool='inpaint',region='hair',operation='restyle',style='curly',color='blond')
        correct=decision(tool='inpaint',region='hair',operation='restyle',style='curly',color='current')
        self.session.tools.mask=Mock(return_value=Image.new('L',(180,180),255))
        self.reply(wrong,correct)
        self.session.interpret('Die Person hat lockige Haare. Die Farbe bleibt aber gleich.')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertIn('Preserve the existing hair color',self.session.pending['plan']['job']['prompt'])

    def test_redundant_anatomy_questions_get_one_model_retry(self):
        cases=[('Der Amorbogen ist mittel höher',clarification('Oberlippe oder Unterlippe?'),
                decision(region='upper_lip',operation='cupid_lift',direction='increase',intensity='medium')),
            ('Die Augen sind mittel offener',clarification('Lidöffnung oder Gesamtgröße, beide oder eines?'),
                decision(region='eyes',operation='opening',direction='increase',intensity='medium'))]
        for text,wrong,correct in cases:
            with self.subTest(text=text):
                self.reply(wrong,correct)
                self.session.interpret(text)
                self.assertEqual(self.session.pending['plan']['decision'],correct)
                self.assertTrue(self.session.last_details['scope_check']['retried'])

    def test_declarative_curly_hair_noop_is_retried_but_negation_is_respected(self):
        noop=dict(schema_version=1,status='noop',action=None,reason='no_change',question=None)
        correct=decision(tool='inpaint',region='hair',operation='restyle',style='curly',color='current')
        self.session.tools.mask=Mock(return_value=Image.new('L',(180,180),255))
        self.reply(noop,correct)
        self.session.interpret('Die Haare der Person sind lockig.')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertIsNone(scope_issue('Die Haare bitte nicht lockig machen',noop))

    def test_darker_hair_does_not_need_texture_question(self):
        correct=decision(tool='color',region='hair',operation='brightness',intensity='strong',direction='decrease')
        correct['action'].pop('color')
        self.session.tools.mask=Mock(return_value=Image.new('L',(180,180),255))
        self.reply(clarification('Dunklere Haarfarbe oder Haarstruktur?'),correct)
        self.session.interpret('Die Haare sind deutlich dunkler')
        self.assertEqual(self.session.pending['plan']['decision'],correct)

    def test_unsupported_tip_depth_is_not_whole_nose_or_repeated_false_choice(self):
        bad=clarification('Meinst du flacher oder kürzer?')
        self.reply(bad,bad)
        plan=self.session.interpret('Die Nasenspitze soll flacher sein')
        self.assertFalse(plan['executable']);self.assertIsNone(self.session.pending)
        self.assertEqual(plan['decision']['reason'],'unsupported')
        self.assertIn('keinen Regler',plan['decision']['question'])
        for operation in ('height','tip_lift'):
            self.assertIsNotNone(scope_issue('Die Nasenspitze deutlich kürzer',decision(region='nose',operation=operation)))
        self.assertEqual(self.session.cursor,0)

    def test_invalid_json_result_is_retried_without_crashing_or_executing(self):
        correct=decision(region='nose',operation='width')
        self.reply(None,correct)
        self.session.interpret('Die Nase schmaler')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.reply(None,None)
        plan=self.session.interpret('Die Nase schmaler')
        self.assertFalse(plan['executable']);self.assertIsNone(self.session.pending)

    def test_rejected_model_turns_and_both_raw_answers_survive_zip_export(self):
        import json
        from zipfile import ZipFile
        bad=clarification('Meinst du flacher oder kürzer?')
        self.reply(bad,bad)
        self.session.interpret('Die Nasenspitze soll flacher sein')
        with ZipFile(BytesIO(self.session.export_bundle())) as archive:
            history=json.loads(archive.read('history.json'))
        turn=history['interpretations'][0]
        self.assertEqual(turn['text'],'Die Nasenspitze soll flacher sein')
        self.assertEqual(turn['details']['scope_check']['first']['decision'],bad)
        self.assertEqual(turn['details']['scope_check']['second'],bad)
        self.assertTrue(turn['details']['scope_check']['rejected'])

    def test_new_regression_cases_have_valid_expected_intents_and_stable_old_benchmark(self):
        from evaluation.scripts.build_cases import build_followup_regressions
        from src.face_actions.contract import validate
        from src.llm_edit.prepare_colab import build_payload
        cases=build_followup_regressions()
        self.assertEqual(len(cases),22)
        for case in cases:
            self.assertEqual(case['split'],'known_regression')
            if isinstance(case['expected'],dict):
                validate(dict(schema_version=1,status='edit',action=case['expected'],reason=None,question=None))
        build_payload()  # Must retain the historical prompt/schema/case hashes.

    def test_new_complete_wish_does_not_include_unrelated_last_confirmed_action(self):
        self.session.history[0]['decision']=decision(region='face',operation='jaw_width',intensity='strong')
        correct=decision(region='upper_lip',operation='cupid_lift',direction='increase')
        self.reply(correct)
        self.session.interpret('Der Amorbogen höher')
        self.assertNotIn('jaw_width',self.engine.interpret.call_args.args[0])
        self.reply(decision(region='upper_lip',operation='cupid_lift',direction='increase',intensity='strong'))
        self.session.history[0]['decision']=correct
        self.session.interpret('Noch deutlich höher')
        self.assertIn('cupid_lift',self.engine.interpret.call_args.args[0])

    def test_raw_model_request_and_metadata_are_preserved_in_committed_step(self):
        import json
        self.engine.metadata=dict(model='controlled-test-model',prompt_version='test')
        correct=decision(region='nose',operation='width')
        self.reply(correct)
        self.session.tools.warp=Mock(return_value=(Image.new('RGB',(180,180),'red'),dict(message='warp')))
        self.session.interpret('Die Nase schmaler')
        record=self.session.apply()
        audit=record['interpretation']
        self.assertEqual(audit['raw'],'controlled model answer')
        self.assertEqual(audit['model_request'],'Die Nase schmaler')
        self.assertEqual(audit['model_metadata']['model'],'controlled-test-model')
        saved=json.loads((Path(record['artifact_folder'])/'step.json').read_text(encoding='utf-8'))
        self.assertEqual(saved['interpretation'],audit)

    def test_angular_chin_has_own_geometry_and_natural_feedback(self):
        from src.warping.face.shapes import target_shape
        from src.warping.face.parameters import FaceParameters
        from src.experimental_lab.geometry import face_regions
        from tests.test_masterprompt_completion import mesh
        region=face_regions(mesh(),(300,300))[0]['face'];original=np.asarray(region['points'])
        changed=target_shape(region,FaceParameters(chin_angularity=.02),'face')
        np.testing.assert_array_equal(changed[[4,6,8]],original[[4,6,8]])
        np.testing.assert_array_equal(changed[:,0],original[:,0])
        self.assertTrue(np.all(changed[[5,7],1]>original[[5,7],1]))
        wrong=decision(region='face',operation='jaw_angularity',direction='increase')
        correct=decision(region='face',operation='chin_angularity',direction='increase')
        self.reply(wrong,correct)
        self.session.interpret('Das Kinn war kantiger')
        self.assertEqual(self.session.pending['plan']['decision'],correct)
        self.assertIn('Kinnunterkante',edit_feedback(correct['action'],{}))
        brow=decision(region='eyebrows',operation='shift_y')['action']
        feedback=edit_feedback(brow,{})
        self.assertIn('höher',feedback);self.assertNotIn('reduziert',feedback)


if __name__=='__main__':unittest.main()

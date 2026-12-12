from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

from src.integrated_prototype.session import IntegratedSession
from src.integrated_prototype.language import GermanInterpreter,clarification
from src.integrated_prototype.dialogue_policy import capability_help,scope_issue,edit_feedback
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


if __name__=='__main__':unittest.main()

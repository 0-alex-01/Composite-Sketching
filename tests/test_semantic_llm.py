"""Protect the semantic experiment from hidden language-rule overrides."""
import json
import unittest
from unittest.mock import patch

from src.llm_edit.semantic import decode_semantic, interpret_semantic, messages_for


class SemanticLLMTests(unittest.TestCase):
    def test_model_controls_all_semantic_fields_without_word_routing(self):
        output={'action':'eyes.size.increase','intensity':'medium','selection':'image-right'}
        with patch('src.llm_edit.semantic.load_model') as load, \
             patch('src.llm_edit.interpreter.prepare_request',side_effect=AssertionError('No language routing')):
            load.return_value.create_chat_completion.return_value={
                'choices':[{'finish_reason':'stop','message':{'content':json.dumps(output)}}]}
            decision=interpret_semantic('Unbekannte Umschreibung ohne festes Merkmalswort')
        self.assertEqual(decision['instruction']['region'],'eyes')
        self.assertEqual(decision['instruction']['intensity'],'medium')
        self.assertEqual(decision['instruction']['selection'],'image-right')

    def test_complete_catalog_and_original_text_are_given_to_the_model(self):
        text='Die untere Lippe bitte moderat dicker.'
        messages=messages_for(text)
        self.assertEqual(messages[-1]['content'],text)
        for value in ('nose','eyes','cloth','lower_thickness','jaw_width'):
            self.assertIn(value,messages[0]['content'])

    def test_invalid_combination_is_still_rejected(self):
        with self.assertRaises(ValueError):
            decode_semantic(json.dumps({'action':'nose.iris_scale.increase','intensity':'small','selection':'all'}))
        with self.assertRaises(ValueError):
            decode_semantic(json.dumps({'action':'nose.width.increase','intensity':'small','selection':'image-left'}))

    def test_clarification_cannot_trigger_an_edit(self):
        decision=decode_semantic(json.dumps({'action':'clarify.multiple_changes','intensity':'strong','selection':'all'}))
        self.assertIsNone(decision['instruction'])
        self.assertEqual(decision['reason'],'multiple_changes')


if __name__=='__main__':
    unittest.main()

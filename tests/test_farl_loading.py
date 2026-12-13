"""FaRL architecture regression with small controlled tensors, no real weights."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from src.face_retrieval.models import build_farl_model


class FarlLoadingTests(unittest.TestCase):
    def setUp(self):
        # A tiny surrogate keeps the test cheap while exercising real strict
        # PyTorch state loading and separate visual/text inference parameters.
        self.target=torch.nn.Module()
        self.target.visual=torch.nn.Linear(3,2)
        self.target.text=torch.nn.Linear(3,2)
        self.state={k:torch.full_like(v,.125) for k,v in self.target.state_dict().items()}
        self.state.update({'visual.mask_token':torch.ones(1),
            'visual.lm_transformer.resblocks.0.attn.in_proj_weight':torch.ones(3,1),
            'visual.ln_lm.weight':torch.ones(1),'visual.lm_head.weight':torch.ones(1)})
        self.clip=SimpleNamespace(CLIP=Mock(return_value=self.target),build_model=Mock(side_effect=AssertionError('architecture inference must not run')))
    def test_masked_pretraining_decoder_cannot_create_phantom_layer(self):
        result=build_farl_model(self.state,self.clip)
        self.assertIs(result,self.target);self.clip.build_model.assert_not_called()
        self.assertEqual(self.clip.CLIP.call_args.kwargs['vision_layers'],12)
        self.assertEqual(self.clip.CLIP.call_args.kwargs['vision_patch_size'],16)
        for key,value in result.state_dict().items():self.assertTrue(torch.equal(value,self.state[key]))
        self.assertIn('visual.mask_token',self.state)  # original checkpoint is unchanged
        self.assertTrue(torch.isfinite(result.visual(torch.ones(1,3))).all())
        self.assertTrue(torch.isfinite(result.text(torch.ones(1,3))).all())
    def test_missing_inference_tensor_is_not_treated_as_optional_pretraining(self):
        del self.state['text.weight']
        with self.assertRaisesRegex(ValueError,'text.weight'):build_farl_model(self.state,self.clip)
    def test_wrong_shape_cannot_leave_random_inference_parameters(self):
        self.state['visual.weight']=torch.ones(8,8)
        with self.assertRaisesRegex(ValueError,'visual.weight'):build_farl_model(self.state,self.clip)


if __name__=='__main__':unittest.main()

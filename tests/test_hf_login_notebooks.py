"""Login UI does not alter benchmark sources; all credentials here are test doubles."""
from contextlib import redirect_stdout
from io import StringIO
import json,os
from pathlib import Path
from types import ModuleType,SimpleNamespace
import unittest
from unittest.mock import Mock,patch

from evaluation.notebooks.prepare_hf_login_notebooks import LOGIN_CODE,PROFILES,build,ROOT


class HuggingFaceLoginTests(unittest.TestCase):
    def run_cell(self,secret=None,prompted='controlled-input',denied=None,download=True):
        hub=ModuleType('huggingface_hub')
        api=Mock();api.auth_check.side_effect=denied;hub.HfApi=Mock(return_value=api)
        hub.get_token=Mock(side_effect=lambda:os.environ.get('HF_TOKEN'))
        google=ModuleType('google');colab=ModuleType('google.colab')
        getter=Mock(return_value=secret) if secret else Mock(side_effect=RuntimeError('Secret missing'))
        colab.userdata=SimpleNamespace(get=getter);google.colab=colab
        output=StringIO();prompt=Mock(return_value=prompted)
        namespace=dict(METHOD_PROFILE='flux-kontext',RUN_MODELS=True,ALLOW_MODEL_DOWNLOAD=download)
        with patch.dict('sys.modules',{'huggingface_hub':hub,'google':google,'google.colab':colab}), \
             patch.dict(os.environ,{},clear=True),patch('getpass.getpass',prompt),redirect_stdout(output):
            try:exec(LOGIN_CODE,namespace)
            except RuntimeError as error:namespace['error']=str(error)
            namespace['configured']=os.environ.get('HF_TOKEN')
        return namespace,api,prompt,output.getvalue()

    def test_secret_is_checked_before_model_loading_and_never_printed(self):
        ns,api,prompt,output=self.run_cell(secret='controlled-secret')
        api.auth_check.assert_called_once_with(repo_id='black-forest-labs/FLUX.1-Kontext-dev',repo_type='model',token='controlled-secret')
        prompt.assert_not_called();self.assertEqual(ns['configured'],'controlled-secret')
        self.assertNotIn('hf_token',ns);self.assertNotIn('controlled-secret',output)

    def test_missing_secret_uses_hidden_prompt(self):
        ns,api,prompt,output=self.run_cell()
        prompt.assert_called_once();self.assertEqual(ns['configured'],'controlled-input')
        self.assertNotIn('controlled-input',output)

    def test_denied_access_explains_account_and_permission_and_does_not_save_token(self):
        error=RuntimeError('controlled server detail');error.response=SimpleNamespace(status_code=403)
        ns,api,prompt,output=self.run_cell(secret='controlled-secret',denied=error)
        self.assertIn('Modellzugriff bestätigen',ns['error']);self.assertIn('Leserecht',ns['error'])
        self.assertNotIn('controlled-secret',ns['error']+output);self.assertIsNone(ns['configured'])

    def test_offline_cache_run_does_not_require_a_token_or_network(self):
        ns,api,prompt,output=self.run_cell(download=False)
        api.auth_check.assert_not_called();prompt.assert_not_called();self.assertIsNone(ns['configured'])

    def test_login_notebooks_preserve_source_and_run_cells_exactly(self):
        for profile in PROFILES:
            original=json.loads((ROOT/f'methods_{profile}_colab.ipynb').read_text(encoding='utf-8'))
            generated=build(profile)
            self.assertEqual(json.loads((ROOT/f'methods_{profile}_login_colab.ipynb').read_text(encoding='utf-8')),generated)
            def cell(nb,needle):return next(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code' and needle in ''.join(c['source']))
            for needle in ('SOURCE=base64.b64decode','outcome=run_model('):self.assertEqual(cell(original,needle),cell(generated,needle))
            for c in generated['cells']:
                if c['cell_type']=='code':compile(''.join(c['source']),'login-notebook','exec')


if __name__=='__main__':unittest.main()

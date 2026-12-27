"""Tunnel failure handling and optional provider wiring without external accounts."""
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from src.appearance.gpu_tunnel import start_tunnel, start_ngrok
from src.appearance.remote_inpainting import RemoteInpainter


class TunnelTests(unittest.TestCase):
    def process(self,lines,code=None):
        process=Mock();process.stdout=iter(lines);process.poll.return_value=code
        return process

    def test_cloudflare_provisioning_429_is_immediate_and_never_retried(self):
        process=self.process(['INF Requesting new quick Tunnel on trycloudflare.com...\n',
            'quick tunnel provisioning failed with status 429\n'],code=1)
        with patch('src.appearance.gpu_tunnel.binary',return_value=Path('/fake/cloudflared')),\
             patch('src.appearance.gpu_tunnel.subprocess.Popen',return_value=process) as spawn:
            started=time.monotonic()
            with self.assertRaisesRegex(RuntimeError,'HTTP 429') as error:start_tunnel(8788,'.cache/unused')
            self.assertLess(time.monotonic()-started,2)
            self.assertIn('SDXL',str(error.exception));self.assertIn('ngrok',str(error.exception))
            self.assertEqual(spawn.call_count,1)

    def test_cloudflare_early_exit_does_not_wait_for_startup_timeout(self):
        process=self.process(['failed to create tunnel\n'],code=1)
        with patch('src.appearance.gpu_tunnel.binary',return_value=Path('/fake/cloudflared')),\
             patch('src.appearance.gpu_tunnel.subprocess.Popen',return_value=process):
            started=time.monotonic()
            with self.assertRaisesRegex(RuntimeError,'failed to create'):start_tunnel(8788,'.cache/unused')
            self.assertLess(time.monotonic()-started,2)

    def test_cloudflare_success_retains_address_and_can_stop_its_process(self):
        process=self.process(['INF https://example-test.trycloudflare.com\n'])
        with patch('src.appearance.gpu_tunnel.binary',return_value=Path('/fake/cloudflared')),\
             patch('src.appearance.gpu_tunnel.subprocess.Popen',return_value=process):
            tunnel=start_tunnel(8788,'.cache/unused')
        self.assertEqual(tunnel.url,'https://example-test.trycloudflare.com')
        tunnel.stop();process.terminate.assert_called_once()

    def ngrok_module(self):
        configs=[]
        def config(**kwargs):
            value=SimpleNamespace(**kwargs);configs.append(value);return value
        module=SimpleNamespace(conf=SimpleNamespace(PyngrokConfig=config),ngrok=Mock())
        module.ngrok.connect.return_value=SimpleNamespace(public_url='https://example.ngrok-free.app')
        return module,configs

    def test_ngrok_uses_explicit_own_config_tls_and_disables_request_inspection(self):
        module,configs=self.ngrok_module()
        with tempfile.TemporaryDirectory() as folder,patch.dict(sys.modules,pyngrok=module):
            tunnel=start_ngrok(8788,folder,' test-account-token ')
            config=configs[0]
            self.assertEqual(config.auth_token,'test-account-token')
            self.assertTrue(config.ngrok_path.startswith(folder))
            self.assertEqual(config.config_version,'2')
            module.ngrok.connect.assert_called_once_with(addr='http://127.0.0.1:8788',proto='http',
                pyngrok_config=config,bind_tls=True,inspect=False)
            module.ngrok.set_auth_token.assert_not_called()
            tunnel.stop()
            module.ngrok.disconnect.assert_called_once_with(tunnel.url,pyngrok_config=config)
            module.ngrok.kill.assert_called_once_with(pyngrok_config=config)

    def test_ngrok_error_never_echoes_account_token(self):
        module,configs=self.ngrok_module();module.ngrok.connect.side_effect=RuntimeError('secret-account-token')
        with tempfile.TemporaryDirectory() as folder,patch.dict(sys.modules,pyngrok=module):
            with self.assertRaisesRegex(RuntimeError,'ngrok konnte nicht starten') as error:
                start_ngrok(8788,folder,'secret-account-token')
        self.assertNotIn('secret-account-token',str(error.exception))
        module.ngrok.kill.assert_called_once_with(pyngrok_config=configs[0])

    def test_transport_sends_interstitial_header_and_keeps_bearer_auth(self):
        result=BytesIO(json.dumps({'ok':True}).encode())
        opener=Mock();opener.open.return_value=result
        with patch('src.appearance.remote_inpainting.build_opener',return_value=opener):
            RemoteInpainter('https://example.ngrok-free.app','test-connection-code-12345').request('/health')
        headers={k.lower():v for k,v in opener.open.call_args.args[0].header_items()}
        self.assertEqual(headers['ngrok-skip-browser-warning'],'1')
        self.assertEqual(headers['authorization'],'Bearer test-connection-code-12345')


if __name__=='__main__':unittest.main()

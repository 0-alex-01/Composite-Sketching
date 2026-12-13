"""Adapters for official pretrained encoders; no training or silent weight fallback."""
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np

FLIP_REPO = 'OpenFace-CQUPT/FLIP'
FLIP_REVISION = 'a699427d1ea8bcfdd6c6a10cee90b711cb1f41ad'
CLIP_REVISION = 'a1d071733d7111c9c014f024669f959182114e33'
FARL_URL = 'https://github.com/FacePerceiver/FaRL/releases/download/pretrained_weights/FaRL-Base-Patch16-LAIONFace20M-ep16.pth'
FARL_CLIP_CONFIG = dict(embed_dim=512,image_resolution=224,vision_layers=12,vision_width=768,
    vision_patch_size=16,context_length=77,vocab_size=49408,transformer_width=512,
    transformer_heads=8,transformer_layers=12)
REGISTRY = {
    'clip': dict(name='CLIP ViT-B/32', architecture='ViT-B/32', source='https://github.com/openai/CLIP', code_revision=CLIP_REVISION),
    'farl': dict(name='FaRL FaceCLIP ep16', architecture='ViT-B/16', source='https://github.com/FacePerceiver/FaRL', checkpoint=FARL_URL, code_revision=CLIP_REVISION),
    'flip': dict(name='FLIP embeddings', architecture='ViT-B/16 + BERT, 256-D projections', source=FLIP_REPO, revision=FLIP_REVISION, checkpoint='ckpt/FLIP-base.pth'),
    'flip_itm': dict(name='FLIP cross-attention', scoring='cosine + positive ITM logit on top-256 embedding candidates', base='flip'),
}


def sha256_file(path):
    value = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def normalize(features):
    values = np.asarray(features, dtype=np.float32)
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if values.ndim != 2 or not np.isfinite(values).all() or np.any(norms <= 1e-12):
        raise ValueError('Ungültige oder leere Modellrepräsentation.')
    return values / norms


def require_weights(model, state):
    """Every inference tensor must be present; unrelated pretraining tensors may be ignored."""
    required = model.state_dict()
    missing = [key for key, tensor in required.items()
               if key not in state or state[key].shape != tensor.shape]
    if missing:
        raise ValueError('Checkpoint inkompatibel; keine Auswertung mit Zufallsgewichten: ' + ', '.join(missing[:12]))
    model.load_state_dict({key: state[key] for key in required}, strict=True)


def build_farl_model(state,clip_model):
    """Official FaceCLIP ViT-B/16 architecture, with every inference tensor checked.

    CLIP.build_model counts *all* visual attention blocks, including FaRL's
    masked-image decoder, and therefore invents a nonexistent 13th image layer.
    Construct the documented architecture without downloading CLIP base weights.
    """
    model=clip_model.CLIP(**FARL_CLIP_CONFIG)
    require_weights(model,state)
    return model.float()


class ClipEncoder:
    def __init__(self, name, directory, device, *, allow_download=False):
        import torch
        import clip
        self.device = device
        directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
        architecture = REGISTRY[name]['architecture']
        checkpoint_url = clip.clip._MODELS[architecture]
        checkpoint_sha = checkpoint_url.split('/')[-2]
        if name == 'farl':
            filename='FaRL-Base-Patch16-LAIONFace20M-ep16.pth'
            candidates=[directory/filename,Path(torch.hub.get_dir())/'checkpoints'/filename]
            path=next((p for p in candidates if p.is_file()),candidates[1])
            if not path.is_file():
                if not allow_download:raise ValueError('FaRL-Text-Bild-Gewichte fehlen. Segmentierungsgewichte sind kein Text-Bild-Encoder.')
                path.parent.mkdir(parents=True,exist_ok=True)
                temporary = path.with_suffix('.download')
                torch.hub.download_url_to_file(FARL_URL, str(temporary))
                temporary.replace(path)
            state = torch.load(path, map_location='cpu', weights_only=True)
            # Build directly from FaRL instead of downloading a redundant CLIP
            # base checkpoint that would immediately be overwritten.
            self.model=build_farl_model(state['state_dict'],clip.model)
            from torchvision.transforms import Compose,Resize,CenterCrop,ToTensor,Normalize,InterpolationMode
            self.preprocess=Compose([Resize(224,interpolation=InterpolationMode.BICUBIC),CenterCrop(224),
                ToTensor(),Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
            checkpoint_url, checkpoint_sha = FARL_URL, sha256_file(path)
            del state
        else:
            filename=checkpoint_url.rsplit('/',1)[-1]
            candidates=[directory/filename,Path.home()/'.cache/clip'/filename,Path(torch.hub.get_dir())/'checkpoints'/filename]
            path=next((p for p in candidates if p.is_file()),None)
            if path is None and not allow_download:raise ValueError('CLIP-Gewichte fehlen. Kein automatischer Download.')
            if path is not None and sha256_file(path)!=checkpoint_sha:raise ValueError('CLIP-Checkpoint unvollständig oder beschädigt.')
            self.model,self.preprocess=clip.load(str(path) if path else architecture,device='cpu',download_root=str(Path.home()/'.cache/clip'))
        self.model = self.model.float().eval().to(device)
        self.metadata = dict(REGISTRY[name], checkpoint=checkpoint_url, checkpoint_sha256=checkpoint_sha,
            adapter_version=2 if name=='farl' else 1, preprocessing=str(self.preprocess), text_context=77,
            clip_source_sha256={filename: sha256_file(Path(clip.__file__).parent / filename)
                                for filename in ('clip.py', 'model.py', 'simple_tokenizer.py', 'bpe_simple_vocab_16e6.txt.gz')},
            scoring='cosine', embedding_dimension=int(self.model.text_projection.shape[1]))
        if name=='farl':self.metadata['architecture_config']=dict(FARL_CLIP_CONFIG)

    def encode_images(self, images):
        import torch
        with torch.inference_mode():
            pixels = torch.stack([self.preprocess(image) for image in images]).to(self.device)
            return normalize(self.model.encode_image(pixels).float().cpu().numpy())

    def encode_text(self, text):
        import clip
        import torch
        # Official tokenizer rejects overlong descriptions instead of silently truncating.
        tokens = clip.tokenize([text], truncate=False).to(self.device)
        with torch.inference_mode():
            return normalize(self.model.encode_text(tokens).float().cpu().numpy())


class FlipEncoder:
    def __init__(self, directory, device, *, allow_download=False):
        import torch
        from torch import nn
        from torchvision import transforms
        from torchvision.transforms import InterpolationMode
        from transformers import BertTokenizer
        from huggingface_hub import hf_hub_download

        files = ['models/fflip.py', 'models/mm.py', 'configs/vision_config.json', 'configs/bert_config.json', 'ckpt/FLIP-base.pth']
        def cached(name):
            for cache in (None,str(directory)):
                try:return Path(hf_hub_download(FLIP_REPO,name,revision=FLIP_REVISION,cache_dir=cache,local_files_only=True))
                except OSError:pass
            if not allow_download:raise ValueError('FLIP-Gewichte oder Quellcode fehlen im vorhandenen Cache. Kein automatischer Download.')
            return Path(hf_hub_download(FLIP_REPO,name,revision=FLIP_REVISION))
        paths = {name:cached(name) for name in files}
        package = types.ModuleType('_retrieval_flip'); package.__path__ = [str(paths['models/mm.py'].parent)]
        sys.modules['_retrieval_flip'] = package
        # Namespace-only adaptation avoids the official repository's generic `models` import.
        module = types.ModuleType('_retrieval_flip.fflip')
        module.__file__ = str(paths['models/fflip.py'])
        sys.modules[module.__name__] = module
        code = paths['models/fflip.py'].read_text(encoding='utf-8').replace('from models.mm import', 'from _retrieval_flip.mm import')
        exec(compile(code, module.__file__, 'exec'), module.__dict__)
        vision = module.VisionConfig.from_json_file(str(paths['configs/vision_config.json']))
        bert = module.BertConfig.from_json_file(str(paths['configs/bert_config.json']))
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased', revision='86b5e0934494bd15c9632b12f734a8a67f723594',local_files_only=not allow_download)
        self.tokenizer.add_special_tokens({'bos_token': '[DEC]'})
        self.tokenizer.add_special_tokens({'additional_special_tokens': ['[ENC]']})
        self.model = nn.Module()
        self.model.visual_encoder = module.VisionModel(vision)
        self.model.text_encoder = module.BertModel(bert, add_pooling_layer=False)
        self.model.text_encoder.resize_token_embeddings(len(self.tokenizer))
        self.model.vision_proj = nn.Linear(vision.hidden_size, 256)
        self.model.text_proj = nn.Linear(bert.hidden_size, 256)
        self.model.itm_head = nn.Linear(bert.hidden_size, 2)
        checkpoint = torch.load(paths['ckpt/FLIP-base.pth'], map_location='cpu', weights_only=True)
        state = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
        require_weights(self.model, state)
        del checkpoint, state
        self.device = device
        self.model = self.model.eval().to(device)
        self.preprocess = transforms.Compose([transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.ToTensor(), transforms.Normalize((.48145466, .4578275, .40821073), (.26862954, .26130258, .27577711))])
        self.metadata = dict(REGISTRY['flip'], adapter_version=1,
            checkpoint_sha256=sha256_file(paths['ckpt/FLIP-base.pth']), preprocessing=str(self.preprocess),
            source_sha256={name: sha256_file(path) for name, path in paths.items() if not name.endswith('.pth')},
            tokenizer_revision='86b5e0934494bd15c9632b12f734a8a67f723594',
            tokenizer_vocab_sha256=hashlib.sha256(json.dumps(self.tokenizer.get_vocab(), sort_keys=True).encode()).hexdigest(),
            embedding_dimension=256, text_max_length=65, scoring='cosine',
            text_policy='Official evaluation: max_length=65, truncation=True, unmodified input IDs for ITM')

    def tokenize(self, text):
        return self.tokenizer([text], padding='max_length', truncation=True, max_length=65, return_tensors='pt').to(self.device)

    def encode_images(self, images):
        import torch
        with torch.inference_mode():
            pixels = torch.stack([self.preprocess(image) for image in images]).to(self.device)
            tokens = self.model.visual_encoder(pixels).last_hidden_state
            return normalize(self.model.vision_proj(tokens[:, 0]).float().cpu().numpy())

    def encode_text(self, text):
        import torch
        inputs = self.tokenize(text)
        with torch.inference_mode():
            features = self.model.text_encoder(inputs.input_ids, attention_mask=inputs.attention_mask, mode='text')
            return normalize(self.model.text_proj(features.last_hidden_state[:, 0]).float().cpu().numpy())

    def rerank(self, text, images):
        import torch
        inputs = self.tokenize(text)
        with torch.inference_mode():
            pixels = torch.stack([self.preprocess(image) for image in images]).to(self.device)
            tokens = self.model.visual_encoder(pixels).last_hidden_state
            output = self.model.text_encoder(inputs.input_ids.repeat(len(images), 1),
                attention_mask=inputs.attention_mask.repeat(len(images), 1), encoder_hidden_states=tokens,
                encoder_attention_mask=torch.ones(tokens.shape[:-1], dtype=torch.long, device=self.device), return_dict=True)
            return self.model.itm_head(output.last_hidden_state[:, 0])[:, 1].float().cpu().numpy()


def release(encoder):
    if encoder is not None:
        encoder.model.to('cpu')
    gc.collect()
    import torch
    if torch.cuda.is_available(): torch.cuda.empty_cache()


def load_encoder(name, directory, device, *, allow_download=False):
    if name not in ('clip', 'farl', 'flip'):
        raise ValueError('Unbekanntes Modell.')
    from src.integrated_prototype.resources import require_ram
    require_ram(3_000_000_000 if name=='flip' else 1_800_000_000,name)
    return FlipEncoder(directory, device,allow_download=allow_download) if name == 'flip' else ClipEncoder(name, directory, device,allow_download=allow_download)

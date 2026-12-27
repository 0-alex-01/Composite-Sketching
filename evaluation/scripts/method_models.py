"""One editing model per process; FLUX reuses the established two-phase NF4 path."""
import gc
import hashlib
from pathlib import Path
import time

from evaluation.scripts import method_comparison as legacy

PROFILES={
    'warp':('warp',),
    'maskgan':('maskgan-global','maskgan-local'),
    'sdxl':('sdxl',),
    'flux-fill':('flux-fill',),
    'flux-kontext':('flux-kontext',),
}
MODEL_IDS={'sdxl':'diffusers/stable-diffusion-xl-1.0-inpainting-0.1',
    'flux-fill':'black-forest-labs/FLUX.1-Fill-dev','flux-kontext':'black-forest-labs/FLUX.1-Kontext-dev'}


def supported(method,task):
    if method=='warp':return task in ('nose_wider','lips_fuller')
    if method.startswith('maskgan'):return task in ('nose_wider','lips_fuller')
    return method in ('sdxl','flux-fill','flux-kontext')


def release():
    gc.collect()
    import torch
    if torch.cuda.is_available():torch.cuda.empty_cache()


class MethodModel:
    def __init__(self,profile,protocol,*,allow_download=False,maskgan_checkpoint=None,flux_quantization='nf4',revision=None,sdxl_cpu_offload=False):
        if profile not in PROFILES:raise ValueError('Unbekanntes Bildmodellprofil.')
        if flux_quantization not in ('nf4','full'):raise ValueError('FLUX_QUANTIZATION muss nf4 oder full sein.')
        self.profile=profile;self.protocol=protocol;self.allow_download=allow_download
        self.checkpoint=maskgan_checkpoint;self.quantization=flux_quantization;self.revision=revision
        self.sdxl_cpu_offload=sdxl_cpu_offload
        self.pipeline=None;self.embeddings={};self.metadata={}

    def load(self):
        started=time.perf_counter();legacy.MODELS.clear();legacy.LABELS.clear();release()
        if self.profile=='warp':self.metadata=dict(model='deterministic local warping',quantization=None)
        elif self.profile=='maskgan':
            from src.maskgan.inference import MaskGAN,sha256
            import torch
            path=Path(self.checkpoint) if self.checkpoint else Path('missing-maskgan-checkpoint')
            if not path.is_file():raise FileNotFoundError('MaskGAN-Checkpoint fehlt: '+str(path))
            legacy.MODELS['maskgan']=MaskGAN(path,device='cuda' if torch.cuda.is_available() else 'cpu')
            self.metadata=dict(model='MaskGAN official generator',checkpoint_sha256=sha256(path),quantization='FP32')
        else:
            import torch
            if not torch.cuda.is_available():raise RuntimeError('Für dieses Bildmodell eine CUDA-Laufzeit verwenden.')
            from huggingface_hub import hf_hub_download
            model_id=MODEL_IDS[self.profile]
            index=Path(hf_hub_download(model_id,'model_index.json',revision=self.revision,local_files_only=not self.allow_download))
            revision=index.parent.name
            self.metadata=dict(model=model_id,revision=revision)
            if self.profile=='sdxl':
                from diffusers import AutoPipelineForInpainting
                from src.appearance.inpainting import SdxlInpainter
                pipe=AutoPipelineForInpainting.from_pretrained(model_id,revision=revision,variant='fp16',
                    torch_dtype=torch.float16,use_safetensors=True,local_files_only=not self.allow_download)
                if self.sdxl_cpu_offload:pipe.enable_model_cpu_offload()
                else:pipe.to('cuda')
                pipe.enable_vae_tiling()
                legacy.MODELS['sdxl']=SdxlInpainter(pipeline=pipe,cpu_offload=self.sdxl_cpu_offload)
                self.metadata.update(quantization='FP16',loading='model CPU offload' if self.sdxl_cpu_offload else 'GPU resident')
                self.metadata.update(preparation='sdxl-prototype-resolution-v2',inference_max_side=1024)
            else:self._load_flux(model_id,revision)
        self.metadata['model_load_seconds']=time.perf_counter()-started
        return self

    def _load_flux(self,model_id,revision):
        import torch
        from diffusers import FluxFillPipeline,FluxKontextPipeline,FluxTransformer2DModel
        from diffusers import BitsAndBytesConfig as DiffusersBits
        from transformers import T5EncoderModel,BitsAndBytesConfig as TransformersBits
        cls=FluxFillPipeline if self.profile=='flux-fill' else FluxKontextPipeline
        dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        common=dict(revision=revision,torch_dtype=dtype,local_files_only=not self.allow_download,low_cpu_mem_usage=True)
        if self.quantization=='full':
            from src.integrated_prototype.resources import require_ram
            require_ram(32_000_000_000,'FLUX ohne Quantisierung')
            self.pipeline=cls.from_pretrained(model_id,**common)
            self.pipeline.enable_model_cpu_offload()
            self.metadata.update(quantization=str(dtype),loading='model CPU offload')
        else:
            # Encode ALL prompts first. The large image transformer is absent.
            text_pipe=encoder=None
            try:
                encoder=T5EncoderModel.from_pretrained(model_id,subfolder='text_encoder_2',
                    quantization_config=TransformersBits(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                        bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=True),device_map='cuda',**common)
                text_pipe=cls.from_pretrained(model_id,transformer=None,vae=None,text_encoder_2=encoder,**common)
                text_pipe.text_encoder.to('cuda')
                for prompt in self.protocol['prompts']:
                    text=prompt['model_prompt']
                    with torch.inference_mode():a,b,_=text_pipe.encode_prompt(prompt=text,prompt_2=text,
                        device=torch.device('cuda'),max_sequence_length=256)
                    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                        raise ValueError('FLUX-Textencoder liefert ungültige Embeddings; keine Bilderzeugung.')
                    self.embeddings[text]=(a.detach().cpu().clone(),b.detach().cpu().clone())
                    del a,b
            finally:
                text_pipe=encoder=None;release()
            transformer=FluxTransformer2DModel.from_pretrained(model_id,subfolder='transformer',
                quantization_config=DiffusersBits(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                    bnb_4bit_compute_dtype=dtype,bnb_4bit_use_double_quant=True),device_map='cuda',**common)
            self.pipeline=cls.from_pretrained(model_id,transformer=transformer,text_encoder=None,text_encoder_2=None,
                tokenizer=None,tokenizer_2=None,**common)
            self.pipeline.vae.to('cuda');del transformer
            self.metadata.update(quantization='NF4 T5 + transformer, double quantization, '+str(dtype),
                loading='separate text/image phases; no CPU offload',max_sequence_length=256,
                embedding_sha256={text:hashlib.sha256(a.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                    for text,(a,b) in self.embeddings.items()})
        self.pipeline.vae.enable_tiling();self.pipeline.vae.enable_slicing()

    def render(self,method,image,points,mask,prompt,seed,folder):
        if self.profile=='sdxl':
            # Keep the frozen text, but use the prototype's real beard operation:
            # "custom" disables its face crop and used to bypass 1024px inference.
            import json
            from src.appearance.packages import request_for,write_request
            from src.face_retrieval.dataset import read_rgb
            beard=prompt['task']=='add_beard'
            request=request_for(image,mask,'beard' if beard else 'custom',
                'add_beard' if beard else 'custom',prompt['model_prompt'],
                dict(seed=seed,steps=25,max_side=1024,guidance=7.5,strength=.99),
                negative_prompt='different person, distorted face, waxy skin, artifacts, jewelry')
            source=write_request(folder/'request.zip',image,mask,request)
            outcome=legacy.MODELS['sdxl'].run(source,folder/'sdxl',allow_upscale=True)
            recorded=json.loads((Path(outcome['folder'])/'request.json').read_text(encoding='utf-8'))
            return read_rgb(Path(outcome['folder'])/'result.png'),dict(request=recorded,
                preparation='sdxl-prototype-resolution-v2',output_resolution=list(image.size))
        if not self.profile.startswith('flux'):
            return legacy.execute(method,image,points,mask,prompt['task'],seed,folder,self.allow_download,
                self.checkpoint,prompt_override=prompt['model_prompt'])
        import torch
        from PIL import Image
        text=prompt['model_prompt']
        conditioning={'prompt':text}
        if self.quantization=='nf4':
            a,b=self.embeddings[text]
            conditioning=dict(prompt_embeds=a.to('cuda'),pooled_prompt_embeds=b.to('cuda'))
        options=dict(image=image,width=image.width,height=image.height,num_inference_steps=50,
            max_sequence_length=256,generator=torch.Generator('cpu').manual_seed(seed))
        if method=='flux-fill':options.update(mask_image=mask,guidance_scale=30.)
        else:options.update(guidance_scale=2.5,_auto_resize=False,max_area=image.width*image.height)
        with torch.inference_mode():raw=self.pipeline(**options,**conditioning).images[0].convert('RGB')
        raw.save(folder/'raw-model.png')
        if raw.size!=image.size:raise ValueError('Bildmodell hat die gemeinsame Vergleichsgröße verändert.')
        result=Image.composite(raw,image,mask) if method=='flux-fill' else raw
        return result,dict(steps=50,guidance=options['guidance_scale'],
            mask_policy='common mask + compositing' if method=='flux-fill' else 'global image editing; no hard mask')

    def close(self):
        self.pipeline=None;self.embeddings.clear();legacy.MODELS.clear();legacy.LABELS.clear();release()

"""Explicit standalone SDXL experiment. No LLM; model loads only on invocation."""
import argparse
import importlib.metadata
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from .packages import MODEL_ID, load_request
from .service import save_result


class SdxlInpainter:
    def __init__(self,*,pipeline=None,device='cuda',local_files_only=False):
        self.pipeline=pipeline
        self.device=device
        self.local_files_only=local_files_only

    def load(self):
        if self.pipeline is not None:return self
        import torch
        if self.device=='cuda' and not torch.cuda.is_available():
            raise ValueError('Keine CUDA-GPU verfügbar. Das vorbereitete Notebook in Colab mit GPU verwenden.')
        from diffusers import AutoPipelineForInpainting
        self.pipeline=AutoPipelineForInpainting.from_pretrained(MODEL_ID,
            torch_dtype=torch.float16 if self.device=='cuda' else torch.float32,
            variant='fp16',use_safetensors=True,local_files_only=self.local_files_only)
        if self.device=='cuda':self.pipeline.enable_model_cpu_offload()
        else:self.pipeline.to('cpu')
        self.pipeline.enable_vae_tiling()
        return self

    def run(self,source,output,*,progress=None):
        # Validate pixels and manifest before any model download or allocation.
        original,mask,request=load_request(source)
        if progress:progress('SDXL laden (beim ersten Aufruf ggf. Gewichte herunterladen)')
        self.load()
        import torch
        options=request['parameters'];started=time.perf_counter()
        scale=min(1.,options['max_side']/max(original.size))
        size=tuple(max(1,round(dimension*scale)) for dimension in original.size)
        inference_size=tuple(max(64,(dimension+63)//64*64) for dimension in size)
        resized=original.resize(size,Image.Resampling.LANCZOS)
        # Generation sees the entire allowed support; final compositing uses the
        # actual soft mask. Padding is never authorized for generation.
        binary=Image.fromarray((np.asarray(mask)>0).astype('uint8')*255).resize(size,Image.Resampling.NEAREST)
        padded=Image.new('RGB',inference_size);padded.paste(resized)
        padded_mask=Image.new('L',inference_size);padded_mask.paste(binary)
        callbacks = {}
        if progress:
            progress('Bild vorbereiten und Diffusion starten')
            def step(pipe, index, _timestep, tensors):
                total = int(getattr(pipe,'num_timesteps',max(1,int(options['steps']*options['strength']))))
                progress(f'Diffusion Schritt {index+1}/{total}')
                return tensors
            callbacks = dict(callback_on_step_end=step,callback_on_step_end_tensor_inputs=[])
        with torch.inference_mode():
            generated=self.pipeline(image=padded,mask_image=padded_mask,prompt=request['prompt'],
                negative_prompt=request['negative_prompt'],width=inference_size[0],height=inference_size[1],
                num_inference_steps=options['steps'],guidance_scale=options['guidance'],strength=options['strength'],
                generator=torch.Generator(device='cpu').manual_seed(options['seed']),**callbacks).images[0]
        if progress:progress('Ergebnis zusammensetzen und Pixelschutz prüfen')
        if generated.size!=inference_size:raise ValueError('Unerwartete Ausgabegröße des Bildmodells.')
        generated=generated.convert('RGB').crop((0,0,*size)).resize(original.size,Image.Resampling.LANCZOS)
        result=Image.composite(generated,original,mask)
        recorded=dict(request,inference_size=list(inference_size),inference_content_size=list(size),
            device=self.device,versions={name:importlib.metadata.version(name) for name in ('torch','diffusers','transformers')})
        folder=Path(output)/uuid4().hex
        metrics=save_result(folder,original,original,mask,result,recorded,time.perf_counter()-started)
        return dict(folder=str(folder),archive=str(folder/'bundle.zip'),metrics=metrics)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('.cache/appearance_inpainting'))
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--local-files-only',action='store_true')
    args=parser.parse_args()
    outcome=SdxlInpainter(device=args.device,local_files_only=args.local_files_only).run(args.request,args.output)
    print('Ergebnis:',outcome['folder'])
    print('ZIP zum Import in die Browseroberfläche:',outcome['archive'])


if __name__=='__main__':main()

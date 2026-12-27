"""Explicit standalone SDXL experiment. No LLM; model loads only on invocation."""
import argparse
import importlib.metadata
from pathlib import Path
import time
from uuid import uuid4

import numpy as np
from PIL import Image

from .packages import MODEL_ID, PREPARATION_VERSION, load_request
from .service import save_result
from .diagnostics import manifest


def inference_crop(image, mask, operation):
    """Give local beard/glasses edits face context rather than mostly background.

    This selects model INPUT, not edit permission. The original full-size mask
    remains authoritative when the generated patch is placed back into the image.
    """
    if operation not in ('add_beard', 'add_moustache', 'remove_beard','add_glasses','remove_glasses'):
        return (0, 0, *image.size)
    left, top, right, bottom = mask.getbbox()
    width, height = right-left, bottom-top
    glasses=operation in ('add_glasses','remove_glasses')
    side = max(64, int(np.ceil(max(width*(1.35 if glasses else 1.7), height*(2.5 if glasses else 2.1)))))
    crop_width, crop_height = min(side, image.width), min(side, image.height)
    # Include more context above the beard: nose, eyes and upper cheeks.
    cx, cy = (left+right)/2, (top+bottom)/2-height*(0 if glasses else .25)
    x = max(0, min(image.width-crop_width, round(cx-crop_width/2)))
    y = max(0, min(image.height-crop_height, round(cy-crop_height/2)))
    return (x, y, x+crop_width, y+crop_height)


class SdxlInpainter:
    def __init__(self,*,pipeline=None,device='cuda',local_files_only=False,cpu_offload=True):
        self.pipeline=pipeline
        self.device=device
        self.local_files_only=local_files_only
        self.cpu_offload=cpu_offload

    def load(self):
        if self.pipeline is not None:return self
        import torch
        if self.device=='cuda' and not torch.cuda.is_available():
            raise ValueError('Keine CUDA-GPU verfügbar. Das vorbereitete Notebook in Colab mit GPU verwenden.')
        from diffusers import AutoPipelineForInpainting
        self.pipeline=AutoPipelineForInpainting.from_pretrained(MODEL_ID,
            torch_dtype=torch.float16 if self.device=='cuda' else torch.float32,
            variant='fp16',use_safetensors=True,local_files_only=self.local_files_only)
        if self.device=='cuda' and self.cpu_offload:self.pipeline.enable_model_cpu_offload()
        elif self.device=='cuda':self.pipeline.to('cuda')
        else:self.pipeline.to('cpu')
        self.pipeline.enable_vae_tiling()
        return self

    def run(self,source,output,*,progress=None,allow_upscale=False):
        # Validate pixels and manifest before any model download or allocation.
        original,mask,request=load_request(source)
        if progress:progress('SDXL bereit; Eingabe vorbereiten' if self.pipeline is not None else 'SDXL laden (beim ersten Aufruf ggf. Gewichte herunterladen)')
        self.load()
        import torch
        gpu_memory=dict(cuda_available=False)
        if self.device=='cuda' and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            free,total=torch.cuda.mem_get_info()
            gpu_memory=dict(cuda_available=True,total_bytes=total,free_bytes_before=free,
                allocated_bytes_before=torch.cuda.memory_allocated(),reserved_bytes_before=torch.cuda.memory_reserved())
        options=request['parameters'];started=time.perf_counter()
        crop=inference_crop(original,mask,request['operation'])
        content=original.crop(crop)
        # SDXL was trained at 1024px. Local face patches use the selected
        # resolution even when the source face is small. Other edits retain
        # the existing full-image sizing behavior.
        local_edit=request['operation'] in ('add_beard','add_moustache','remove_beard','add_glasses','remove_glasses')
        scale=options['max_side']/max(content.size)
        if not local_edit and not allow_upscale:scale=min(1.,scale)
        size=tuple(max(1,round(dimension*scale)) for dimension in content.size)
        inference_size=tuple(max(64,(dimension+63)//64*64) for dimension in size)
        resized=content.resize(size,Image.Resampling.LANCZOS)
        # Generation sees the entire allowed support; final compositing uses the
        # actual soft mask. Padding is never authorized for generation.
        binary=Image.fromarray((np.asarray(mask.crop(crop))>0).astype('uint8')*255).resize(size,Image.Resampling.NEAREST)
        padded=Image.new('RGB',inference_size);padded.paste(resized)
        padded_mask=Image.new('L',inference_size);padded_mask.paste(binary)
        callbacks = {}
        if progress:
            progress('Gesichtsausschnitt vorbereiten und Diffusion starten' if local_edit else 'Bild vorbereiten und Diffusion starten')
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
        if gpu_memory['cuda_available']:
            torch.cuda.synchronize()
            gpu_memory.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),free_bytes_after=torch.cuda.mem_get_info()[0])
        if generated.size!=inference_size:raise ValueError('Unerwartete Ausgabegröße des Bildmodells.')
        native=generated.convert('RGB')
        generated=native.crop((0,0,*size)).resize(content.size,Image.Resampling.LANCZOS)
        restored=original.copy();restored.paste(generated,crop[:2])
        result=Image.composite(restored,original,mask)
        diagnostics={'model_output.png':native,'raw_candidate.png':restored,
            'inference_image.png':padded,'inference_mask.png':padded_mask}
        recorded=dict(request,inference_size=list(inference_size),inference_content_size=list(size),
            inference_crop=list(crop),preparation_version=PREPARATION_VERSION,
            resolution_policy='requested_max_side' if local_edit or allow_upscale else 'downscale_only',
            gpu_memory=gpu_memory,diagnostics=manifest(diagnostics),
            device=self.device,versions={name:importlib.metadata.version(name) for name in ('torch','diffusers','transformers')})
        folder=Path(output)/uuid4().hex
        metrics=save_result(folder,original,original,mask,result,recorded,time.perf_counter()-started,diagnostics=diagnostics)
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

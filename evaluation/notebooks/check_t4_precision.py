"""Small GPU precision diagnostic; no Hugging Face login, models or downloads.

This microbenchmark cannot establish FLUX image quality or end-to-end speed.
It deliberately does not change benchmark model code or any saved results.
"""
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import statistics
import time


def dtype_support(torch):
    default=bool(torch.cuda.is_bf16_supported())
    try:
        native=bool(torch.cuda.is_bf16_supported(including_emulation=False))
        query='is_bf16_supported(including_emulation=False)'
    except TypeError:
        native=torch.cuda.get_device_capability()[0]>=8
        query='device capability fallback; including_emulation keyword unavailable'
    return dict(bf16_default_query=default,bf16_native=native,native_query=query,
        current_adapter_selection='bfloat16' if default else 'float16',
        emulated_bf16_can_be_selected=default and not native)


def run(sizes=(1024,2048),repeats=10,warmup=3):
    import torch
    result=dict(purpose='GPU dtype support and synthetic matrix multiplication; no image-model inference.',
        python=platform.python_version(),torch=torch.__version__,cuda_version=torch.version.cuda,
        cuda_available=bool(torch.cuda.is_available()),sizes=list(sizes),repeats=repeats,warmup=warmup,measurements=[])
    for package in ('bitsandbytes','diffusers','transformers'):
        try:result[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:pass
    if not result['cuda_available']:
        result.update(status='not_run_no_cuda',explanation='Diesen Test in einer Colab-GPU-Laufzeit ausführen; keine erfundenen GPU-Zeiten.')
        return result
    device=torch.device('cuda',torch.cuda.current_device());capability=torch.cuda.get_device_capability(device)
    free,total=torch.cuda.mem_get_info(device)
    result.update(gpu=torch.cuda.get_device_name(device),compute_capability=list(capability),
        free_bytes_before=free,total_bytes=total,dtype_support=dtype_support(torch))
    if free<256*1024**2:raise RuntimeError('Für den kleinen Test mindestens 256 MiB GPU-Speicher freigeben.')
    generator=torch.Generator(device=device).manual_seed(42)
    for size in sizes:
        # Shared finite FP32 inputs, not model tensors. No global RNG is changed.
        left=torch.randn((size,size),device=device,generator=generator)/math.sqrt(size)
        right=torch.randn((size,size),device=device,generator=generator)/math.sqrt(size)
        reference=left@right
        torch.cuda.synchronize(device)
        for label,dtype in (('FP16',torch.float16),('BF16',torch.bfloat16)):
            row=dict(matrix_size=size,dtype=label)
            a=b=output=None
            try:
                a=left.to(dtype);b=right.to(dtype)
                for _ in range(warmup):output=a@b
                torch.cuda.synchronize(device)
                gpu_times=[];wall_times=[]
                for _ in range(repeats):
                    begin=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
                    started=time.perf_counter();begin.record();output=a@b;end.record();end.synchronize()
                    wall_times.append((time.perf_counter()-started)*1000)
                    gpu_times.append(begin.elapsed_time(end))
                finite=bool(torch.isfinite(output).all().item())
                row.update(status='completed' if finite else 'nonfinite_output',output_finite=finite,
                    median_gpu_ms=statistics.median(gpu_times),median_wall_ms=statistics.median(wall_times),
                    relative_rmse=float(((output.float()-reference).square().mean().sqrt()/reference.square().mean().sqrt().clamp_min(1e-12)).item()) if finite else None)
            except Exception as error:
                row.update(status='failed',error_type=type(error).__name__,error=str(error))
            finally:
                a=b=output=None
            result['measurements'].append(row)
        del left,right,reference
    result['bf16_to_fp16_gpu_time_ratio']={}
    for size in sizes:
        times={row['dtype']:row['median_gpu_ms'] for row in result['measurements'] if row['matrix_size']==size and row['status']=='completed'}
        if set(times)=={'FP16','BF16'} and times['FP16']>0:
            result['bf16_to_fp16_gpu_time_ratio'][str(size)]=times['BF16']/times['FP16']
    result.update(status='completed' if all(row['status']=='completed' for row in result['measurements']) else 'completed_with_failures',
        interpretation='A larger BF16/FP16 ratio means slower BF16 in this synthetic matmul only. '
        'It is not a measured FLUX speedup. Changing FLUX dtype requires a separate model run with finite embeddings, image inspection and identical prompt/seed.')
    return result


def save_report(report,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return path


if __name__=='__main__':
    report=run();print(json.dumps(report,ensure_ascii=False,indent=2))
    print('Saved:',save_report(report,'t4-precision-report.json'))

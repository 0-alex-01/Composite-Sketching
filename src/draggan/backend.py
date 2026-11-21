"""Bounded W+ inversion baseline and adapter to the official DragGAN renderer."""
from contextlib import contextmanager
from functools import wraps
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image

from src.dragdiffusion.experiment import ROOT, fingerprint, source_info, write_json
from .setup_backend import check_upstream, file_hash, REVISION
from .progress import report


@contextmanager
def runtime(upstream, ops):
    upstream = check_upstream(upstream or ROOT/'external/DragGAN')
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('DragGAN benötigt für diese Versuche eine CUDA-GPU.')
    for name in ['dnnlib', 'legacy', 'viz', 'training', 'torch_utils']:
        module = sys.modules.get(name)
        if module:
            origin = getattr(module, '__file__', None)
            if not origin or not Path(origin).resolve().is_relative_to(upstream):
                raise RuntimeError(f'Fremdes {name}-Modul geladen. Neuen Python-Prozess verwenden.')
    sys.path.insert(0, str(upstream))
    replaced = []
    try:
        if ops == 'ref':
            # Official reference implementations, using CUDA tensors but no nvcc compilation.
            for name, function in [('bias_act', 'bias_act'), ('upfirdn2d', 'upfirdn2d')]:
                module = importlib.import_module('torch_utils.ops.'+name)
                original = getattr(module, function)
                def reference(*args, _original=original, **kwargs):
                    kwargs['impl'] = 'ref'
                    return _original(*args, **kwargs)
                replaced.append((module, function, original))
                setattr(module, function, wraps(original)(reference))
        elif ops != 'cuda':
            raise ValueError('Unbekannter Operator-Modus.')
        print(f'[GPU] {torch.cuda.get_device_name()} | Operatoren: {ops}', flush=True)
        renderer = importlib.import_module('viz.renderer').Renderer(disable_timing=True)
        yield torch, renderer
    finally:
        for module, function, original in replaced:
            setattr(module, function, original)
        sys.path.remove(str(upstream))


def load_generator(renderer, model, image):
    model = Path(model).resolve()
    if not model.is_file() or 'stylegan2' not in model.name.lower():
        raise ValueError('Vorhandenen, vertrauenswürdigen StyleGAN2-Checkpoint mit stylegan2 im Dateinamen angeben.')
    print('[Modell] SHA256 prüfen und Generator laden ...', flush=True)
    digest = file_hash(model)
    generator = renderer.get_network(str(model), 'G_ema').eval().requires_grad_(False)
    if generator.img_resolution != image.width or image.width != image.height or generator.c_dim != 0:
        raise ValueError('Modellauflösung oder Konditionierung passt nicht zum vorbereiteten Bild.')
    return generator, digest


def tensor_image(tensor):
    array = (tensor[0].detach().float()*127.5+128).clamp(0, 255).to(dtype=__import__('torch').uint8)
    return Image.fromarray(array.permute(1, 2, 0).cpu().numpy())


def atomic_checkpoint(torch, path, value):
    path = Path(path); temporary = path.with_suffix('.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def inversion_identity(recipe, model_hash, vgg_hash):
    import hashlib
    config = recipe['config']
    values = {'method': 'wplus_lpips_mse_v1_fixed_noise', 'image': recipe['image_sha256'],
              'model': model_hash, 'vgg': vgg_hash, 'upstream': REVISION,
              'config': {key: config[key] for key in ['seed', 'inversion_lr', 'pixel_weight', 'lpips_weight', 'ops']}}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def invert(recipe, image, state, model, vgg, *, upstream=None, stop_after=None, resume=False):
    state = Path(state); config = recipe['config']
    total = config['inversion_steps']
    if stop_after is not None and stop_after < 1:
        raise ValueError('stop-after muss positiv sein.')
    if state.exists() and not resume:
        raise ValueError('Inversionsordner existiert. --resume oder neuen --state verwenden.')
    if resume and not (state/'checkpoint.pt').is_file():
        raise ValueError('--resume benötigt einen vorhandenen checkpoint.pt.')
    with runtime(upstream, config['ops']) as (torch, renderer):
        device = renderer._device
        generator, model_hash = load_generator(renderer, model, image)
        print('[Inversion] Wahrnehmungsmodell laden ...', flush=True)
        vgg_hash = file_hash(vgg)
        identity = inversion_identity(recipe, model_hash, vgg_hash)
        detector = torch.jit.load(str(vgg), map_location=device).eval().requires_grad_(False)
        torch.manual_seed(config['seed']); np.random.seed(config['seed'])
        w = generator.mapping.w_avg.detach().float().reshape(1, 1, -1).repeat(1, generator.num_ws, 1).requires_grad_(True)
        optimizer = torch.optim.Adam([w], lr=config['inversion_lr'])
        start = 0
        checkpoint = None
        if resume:
            checkpoint = torch.load(state/'checkpoint.pt', map_location=device, weights_only=True)
            if checkpoint['identity'] != identity:
                raise ValueError('Checkpoint gehört zu anderem Bild, Modell oder Inversionsparametern.')
            start = checkpoint['step']
            with torch.no_grad():
                w.copy_(checkpoint['w'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            if start > total:
                raise ValueError('Checkpoint liegt hinter dem angeforderten Schrittbudget.')
        target = torch.tensor(np.asarray(image).copy().transpose(2, 0, 1), dtype=torch.float32, device=device).unsqueeze(0)
        import torch.nn.functional as F
        def features(pixels):
            return detector(F.interpolate(pixels, size=(256, 256), mode='area'), resize_images=False, return_lpips=True)
        with torch.no_grad():
            target_features = features(target)
        target_normalized = target/127.5-1
        state.mkdir(parents=True, exist_ok=True)
        end = min(total, start+stop_after) if stop_after is not None else total
        started = time.perf_counter()
        elapsed_before = float(checkpoint.get('elapsed_seconds', 0)) if checkpoint else 0.0
        report('W+ Inversion', start, total, status='start')
        for step in range(start, end):
            synthesized = generator.synthesis(w, noise_mode='const', force_fp32=True)
            pixel_loss = F.mse_loss(synthesized, target_normalized)
            perceptual_loss = (features((synthesized+1)*127.5)-target_features).square().mean()
            loss = config['pixel_weight']*pixel_loss + config['lpips_weight']*perceptual_loss
            if not torch.isfinite(loss):
                raise RuntimeError('Inversionsverlust nicht endlich; letzten Checkpoint behalten.')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            current = step+1
            report('W+ Inversion', current, total, loss=round(loss.item(), 6))
            if current % config['checkpoint_every'] == 0 or current == end:
                atomic_checkpoint(torch, state/'checkpoint.pt', {
                    'identity': identity, 'step': current, 'w': w.detach(), 'optimizer': optimizer.state_dict(),
                    'elapsed_seconds': elapsed_before+time.perf_counter()-started})
        with torch.no_grad():
            reconstructed = tensor_image(generator.synthesis(w, noise_mode='const', force_fp32=True))
        # One overwritten preview in the state directory, not an image per iteration.
        from .artifacts import mark
        mark(reconstructed).save(state/'preview.png')
        metadata = {'schema_version': 1, 'method': 'wplus_lpips_mse_v1_fixed_noise', 'identity': identity,
                    'image_sha256': fingerprint(image), 'model_sha256': model_hash, 'vgg_sha256': vgg_hash,
                    'upstream_commit': REVISION, 'steps_completed': end, 'steps_planned': total,
                    'complete': end == total, 'source': source_info(),
                    'elapsed_seconds': elapsed_before+time.perf_counter()-started,
                    'versions': {p: importlib.metadata.version(p) for p in ['torch', 'numpy', 'Pillow']}}
        write_json(state/'inversion.json', metadata)
        print(f'[Inversion] {end}/{total} Schritte. Checkpoint: {state}', flush=True)
        return reconstructed, metadata


def drag(recipe, image, mask, state, model, *, upstream=None):
    from src.dragdiffusion.experiment import read_json
    state = Path(state); config = recipe['config']
    metadata = read_json(state/'inversion.json')
    if not metadata['complete'] or metadata['image_sha256'] != fingerprint(image):
        raise ValueError('Vollständige, zum Arbeitsbild passende Inversion erforderlich.')
    with runtime(upstream, config['ops']) as (torch, renderer):
        device = renderer._device
        generator, model_hash = load_generator(renderer, model, image)
        checkpoint = torch.load(state/'checkpoint.pt', map_location=device, weights_only=True)
        if model_hash != metadata['model_sha256'] or checkpoint['identity'] != metadata['identity']:
            raise ValueError('Modell oder Checkpoint passt nicht zur Inversion.')
        if inversion_identity(recipe, model_hash, metadata['vgg_sha256']) != metadata['identity']:
            raise ValueError('Inversionsparameter wurden geändert. Passendes Rezept oder neue Inversion verwenden.')
        # Ensure the last checkpoint really corresponds to the completed inversion.
        if checkpoint['step'] != metadata['steps_completed'] or metadata['upstream_commit'] != REVISION:
            raise ValueError('Checkpoint und Inversionsmetadaten stimmen nicht überein.')
        dnnlib = importlib.import_module('dnnlib')
        result = dnnlib.EasyDict()
        renderer.init_network(result, pkl=str(Path(model).resolve()), w_load=checkpoint['w'].float(),
                              w_plus=True, noise_mode='const', lr=config['drag_lr'])
        renderer.G.eval().requires_grad_(False)
        points = [[int(round(y)), int(round(x))] for x, y in recipe['points'][::2]]
        targets = [[int(round(y)), int(round(x))] for x, y in recipe['points'][1::2]]
        # Renderer expects 1 = protected; our public mask consistently uses white = editable.
        protection = torch.tensor((np.asarray(mask) == 0).astype(np.float32), device=device)
        started = time.perf_counter(); reached = False; steps = 0
        report('DragGAN', 0, config['drag_steps'], max_distance_px=round(max_dist(points, targets), 2))
        for index in range(config['drag_steps']):
            renderer._render_drag_impl(result, points=points, targets=targets, mask=protection,
                                       lambda_mask=config['lambda_mask'], reg=0, feature_idx=5,
                                       r1=3, r2=12, is_drag=True, to_pil=True)
            steps = index+1
            report('DragGAN', steps, config['drag_steps'], max_distance_px=round(max_dist(points, targets), 2))
            if result.stop:
                reached = True; break
        # The renderer exposes an image from before its last optimizer step: render once more.
        renderer._render_drag_impl(result, is_drag=False, to_pil=True)
        print(f'[DragGAN] Fertig: {steps}/{config["drag_steps"]} Schritte; '
              f'Tracker-Zielkriterium erreicht: {reached}.', flush=True)
        return result.image.convert('RGB'), dict(metadata, mode='drag', drag_steps_completed=steps,
                     drag_steps_budget=config['drag_steps'], stopped_by_tracker=reached,
                     tracker_max_distance_px=max_dist(points, targets),
                     tracker_points_xy=[[x, y] for y, x in points],
                     editing_seconds=time.perf_counter()-started, source=source_info(), ops=config['ops'])


def max_dist(points, targets):
    return max(float(np.linalg.norm(np.asarray(point)-np.asarray(target))) for point, target in zip(points, targets))

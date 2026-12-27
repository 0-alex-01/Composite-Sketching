"""Self-contained Colab inference and evaluation; heavy imports occur on the GPU host."""
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import time
import types
from contextlib import nullcontext

MODEL_ID = 'Qwen/Qwen3-14B'
MODEL_REVISION = '40c069824f4251a91eefaf281ebe4c544efd3e18'
MODEL_PROFILES = {
    'qwen2.5-1.5b': dict(model='Qwen/Qwen2.5-1.5B-Instruct',revision='989aa7980e4cf806f80c7fef2b1adb7bc71aa306',min_total_gib=3,min_free_gib=2,disk_gib=6),
    'qwen3-4b': dict(model='Qwen/Qwen3-4B-Instruct-2507',revision='cdbee75f17c01a7cc42f958dc650907174af0554',min_total_gib=6,min_free_gib=4,disk_gib=12),
    'qwen3-14b': dict(model=MODEL_ID,revision=MODEL_REVISION,min_total_gib=14,min_free_gib=12,disk_gib=35),
}
PACKAGES = ('transformers==4.57.1', 'accelerate==1.11.0',
            'bitsandbytes==0.48.2', 'lm-format-enforcer==0.11.3',
            'huggingface-hub==0.36.0', 'tokenizers==0.22.1')


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def contract_for(payload):
    """Use the exact project decoder/validator copied when the notebook was built."""
    for key, value in payload['integrity'].items():
        content = payload[key]
        encoded = content if isinstance(content, str) else json.dumps(content, sort_keys=True)
        if digest(encoded) != value:
            raise ValueError('Notebook-Snapshot verändert: '+key)
    contract = types.ModuleType('frozen_warping_contract')
    exec(payload['contract_source'], contract.__dict__)
    return contract


def generation_options(max_tokens, eos, pad):
    """Explicit kwargs override model defaults, including library-default False.

    Transformers 4.57 can replace False in a GenerationConfig with a model's
    True. Passing the policy directly and disabling default merging avoids it.
    """
    return dict(use_model_defaults=False,do_sample=False,num_beams=1,
                temperature=1.,top_p=1.,top_k=None,max_new_tokens=max_tokens,
                repetition_penalty=1.,use_cache=True,eos_token_id=eos,pad_token_id=pad)


def expanded_kv_sdpa(module,query,key,value,attention_mask=None,dropout=0.,scaling=None,is_causal=None,**kwargs):
    """Equivalent GQA with explicit KV repetition; avoid CUDA's GQA math fallback.

    In Torch 2.11 enable_gqa=True excludes the efficient kernel. On a T4 this
    can materialize quadratic FP32 attention scores for the complete prompt.
    Keep the complete prompt, causal mask and scaling; use fused CUDA kernels.
    """
    import torch
    from torch.nn.attention import sdpa_kernel,SDPBackend
    from transformers.integrations.sdpa_attention import repeat_kv
    if query.shape[1]!=key.shape[1]:
        groups=query.shape[1]//key.shape[1]
        key=repeat_kv(key,groups);value=repeat_kv(value,groups)
    if attention_mask is not None and attention_mask.ndim==4:
        attention_mask=attention_mask[:,:,:,:key.shape[-2]]
    if is_causal is None:is_causal=bool(query.shape[2]>1 and attention_mask is None and getattr(module,'is_causal',True))
    context=sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION,SDPBackend.FLASH_ATTENTION]) if query.device.type=='cuda' else nullcontext()
    with context:
        output=torch.nn.functional.scaled_dot_product_attention(query,key,value,attn_mask=attention_mask,
            dropout_p=dropout,scale=scaling,is_causal=is_causal,enable_gqa=False)
    return output.transpose(1,2).contiguous(),None


def configure_attention(*,probe=False):
    from transformers import AttentionInterface,AttentionMaskInterface
    from transformers.masking_utils import sdpa_mask
    name='sdpa_explicit_kv_v1'
    AttentionInterface.register(name,expanded_kv_sdpa)
    AttentionMaskInterface.register(name,sdpa_mask)
    if probe:
        import torch
        # Check kernel availability BEFORE downloading/loading large weights.
        with torch.inference_mode():
            q=torch.zeros((1,4,32,128),dtype=torch.float16,device='cuda:0')
            k=torch.zeros((1,2,32,128),dtype=torch.float16,device='cuda:0')
            expanded_kv_sdpa(None,q,k,k)
            torch.cuda.synchronize()
    return name


class CacheSpaceError(RuntimeError):
    def __init__(self,storage):
        self.cache_storage=storage
        self.failure_kind='cache_space'
        hint=("Für den Colab-Test MODEL_CACHE_ROOT='/content/model-cache' verwenden; "
              "Ergebnisse können weiterhin auf Drive liegen. Nach einem Cachewechsel die Python-Sitzung neu starten."
              if storage['cache_dir'].startswith('/content/drive/') else
              "Einen Gewichtscache auf einem Dateisystem mit genügend freiem Platz wählen.")
        super().__init__(f"Zu wenig Platz im Gewichtscache für {storage['model']}: "
            f"{storage['cache_dir']}; frei {storage['free_bytes']/1024**3:.2f} GiB, "
            f"eingeplante Reserve {storage['minimum_free_bytes']/1024**3:.1f} GiB. "
            "Das betrifft Festplattenspeicher, nicht GPU-RAM. "+hint)


def inspect_cache_storage(cache_dir,model,required_gib,*,cached):
    """Measure the filesystem actually used by both HF loaders, before downloads."""
    cache_dir=Path(cache_dir).expanduser().resolve();cache_dir.mkdir(parents=True,exist_ok=True)
    usage=shutil.disk_usage(cache_dir)
    storage=dict(cache_dir=str(cache_dir),model=model,total_bytes=usage.total,used_bytes=usage.used,
        free_bytes=usage.free,minimum_free_bytes=int(required_gib*1024**3),weights_cached=cached)
    print(f"Gewichtscache {cache_dir}: {usage.free/1024**3:.2f} GiB frei; "
          +('Gewichte bereits vorhanden.' if cached else f'Reserve für Download: {required_gib} GiB.'),flush=True)
    if not cached and usage.free<storage['minimum_free_bytes']:raise CacheSpaceError(storage)
    return storage


class ColabInterpreter:
    dialogue_protocol = 'face-dialogue-v3.2'
    def __init__(self, payload):
        self.payload = payload
        self.contract = contract_for(payload)
        self.model = None
        profile=payload.get('model_profile','qwen3-14b')
        if profile not in MODEL_PROFILES:raise ValueError('Unbekanntes Qwen-Modellprofil.')
        self.profile=MODEL_PROFILES[profile]
        self.model_id,self.model_revision=self.profile['model'],self.profile['revision']
        self.n_ctx=payload.get('context_tokens',4096)
        self.max_tokens=payload.get('max_output_tokens',256 if hasattr(self.contract,'messages_for_request') else 128)
        if type(self.n_ctx) is not int or self.n_ctx not in (4096,8192) or type(self.max_tokens) is not int or self.max_tokens not in (128,256,384):
            raise ValueError('Nicht unterstütztes Kontext-/Ausgabelimit.')

    def load(self):
        import torch
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError('Keine CUDA-GPU. In Colab unter Laufzeit > Laufzeittyp ändern eine GPU wählen.')
        free, total = torch.cuda.mem_get_info()
        if total < self.profile['min_total_gib'] * 1024**3 or free < self.profile['min_free_gib'] * 1024**3:
            raise RuntimeError(f"Für {self.model_id} mindestens {self.profile['min_total_gib']} GiB GPU-Speicher und {self.profile['min_free_gib']} GiB frei benötigt. Andere Modelle freigeben oder größere GPU wählen.")
        from huggingface_hub.constants import HF_HUB_CACHE
        cache_parent=Path(HF_HUB_CACHE).expanduser().resolve()
        # Check and load from the same explicit cache, including on environments
        # with a conflicting legacy TRANSFORMERS_CACHE setting.
        index = try_to_load_from_cache(self.model_id, 'model.safetensors.index.json', revision=self.model_revision,cache_dir=cache_parent)
        cached = False
        if isinstance(index, str):
            shards = set(json.loads(Path(index).read_text())['weight_map'].values())
            cached = all(isinstance(try_to_load_from_cache(self.model_id, shard, revision=self.model_revision,cache_dir=cache_parent), str)
                         for shard in shards)
        else:
            cached=isinstance(try_to_load_from_cache(self.model_id,'model.safetensors',revision=self.model_revision,cache_dir=cache_parent),str)
        local_only = not self.payload.get('allow_model_download', True)
        if local_only and not cached:
            raise RuntimeError('Qwen-Gewichte fehlen im HF-Cache. In der Notebook-Konfiguration ALLOW_MODEL_DOWNLOAD bewusst aktivieren oder den vorhandenen Cache einbinden.')
        cache_storage=inspect_cache_storage(cache_parent,self.model_id,self.profile['disk_gib'],cached=cached)
        attention=configure_attention(probe=True)
        disk_free=cache_storage['free_bytes']
        print(f'GPU: {torch.cuda.get_device_name(0)}; VRAM frei: {free/1024**3:.1f} GiB; Cache frei: {disk_free/1024**3:.1f} GiB', flush=True)
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        started = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.model_revision,
                                                       trust_remote_code=False, local_files_only=local_only,cache_dir=cache_parent)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, revision=self.model_revision, trust_remote_code=False,
            local_files_only=local_only,cache_dir=cache_parent,
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16),
            torch_dtype=torch.float16, device_map={'': 0}, low_cpu_mem_usage=True,
            attn_implementation=attention)
        self.model.eval()
        torch.cuda.synchronize()
        model_load_seconds = time.perf_counter()-started
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
        parser_start = time.perf_counter()
        # Reuse immutable vocabulary data, but not per-answer parser state.
        self.tokenizer_data = build_token_enforcer_tokenizer_data(self.tokenizer)
        self.metadata = dict(model=self.model_id, model_revision=self.model_revision,
            backend='transformers+bitsandbytes+lm-format-enforcer',cache_storage=cache_storage,
            attention_implementation=attention,grammar_policy=self.payload.get('grammar_policy','legacy'),
            quantization='NF4 4bit double-quant, FP16 compute',
            model_load_seconds=round(model_load_seconds, 3),
            parser_setup_seconds=round(time.perf_counter()-parser_start, 3),
            gpu=torch.cuda.get_device_name(0), gpu_total_bytes=total,
            gpu_free_bytes_before_load=free, python_version=platform.python_version(),
            torch_version=torch.__version__, cuda_version=torch.version.cuda,
            packages={name: importlib.metadata.version(name)
                      for name in ('transformers', 'accelerate', 'bitsandbytes',
                                   'lm-format-enforcer', 'huggingface-hub', 'tokenizers')},
            prompt_version=self.payload['prompt_version'],
            generation_policy='explicit-greedy-v1',
            settings=dict(n_ctx=self.n_ctx, do_sample=False, use_model_defaults=False,num_beams=1,
                          temperature=1.,top_p=1.,top_k=None,seed=42,
                          max_tokens=self.max_tokens,
                          repeat_penalty=1., enable_thinking=False),
            chat_template_sha256=digest(self.tokenizer.chat_template))
        print('Modell geladen. Es findet kein Training statt.', flush=True)
        return self

    def interpret(self, text):
        self.last_inference=dict(phase='preparation')
        import torch
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        if self.model is None:
            raise RuntimeError('Zuerst engine.load() ausführen.')
        context_limit = 10000 if hasattr(self.contract, 'schema_for_request') else 4000
        if not isinstance(text, str) or not text.strip() or len(text) > context_limit:
            raise ValueError('Bitte eine Anweisung mit 1 bis 4000 Zeichen eingeben.')
        system_prompt=self.payload['system_prompt']
        if hasattr(self.contract,'prompt_for_request'):
            system_prompt=self.contract.prompt_for_request(system_prompt,text)
        messages = [{'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': text}]
        if hasattr(self.contract,'messages_for_request'):
            messages=self.contract.messages_for_request(system_prompt,text)
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors='pt', add_special_tokens=False).to('cuda:0')
        length = inputs['input_ids'].shape[-1]
        self.last_inference.update(input_tokens=length,attention_implementation=self.metadata.get('attention_implementation'),
            prompt_version=self.payload['prompt_version'],phase='generation')
        max_tokens=self.max_tokens
        if length + max_tokens > self.n_ctx:
            raise ValueError('Anweisung überschreitet den Vergleichskontext; kein Abschneiden.')
        # A new parser per independent request; no state from the previous answer.
        schema = self.contract.schema_for_request(text) if hasattr(self.contract, 'schema_for_request') else self.payload['schema']
        prefix = build_transformers_prefix_allowed_tokens_fn(self.tokenizer_data, JsonSchemaParser(schema))
        eos = self.model.generation_config.eos_token_id
        options=generation_options(max_tokens,eos,
            self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id)
        # Resolve with the installed Transformers implementation and log the
        # effective settings, rather than trusting a descriptive metadata label.
        effective,_=self.model._prepare_generation_config(None,**options)
        mode=effective.get_generation_mode().value
        if effective.do_sample or effective.num_beams!=1 or mode!='greedy_search':
            raise RuntimeError('Die Laufzeit hat den vorgeschriebenen Greedy-Modus nicht übernommen.')
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(**inputs, **options,
                                            prefix_allowed_tokens_fn=prefix)
        torch.cuda.synchronize()
        ids = generated[0, length:].tolist()
        raw = self.tokenizer.decode(ids, skip_special_tokens=True)
        details = dict(raw=raw, input_tokens=length, output_tokens=len(ids),
                       generation_settings=dict(mode=mode,do_sample=effective.do_sample,num_beams=effective.num_beams,
                           temperature=effective.temperature,top_p=effective.top_p,top_k=effective.top_k,
                           max_new_tokens=effective.max_new_tokens,use_model_defaults=False),
                       prompt_version=self.payload['prompt_version'],message_roles=[message['role'] for message in messages],
                       system_prompt_sha256=digest(messages[0]['content']),
                       generation_seconds=round(time.perf_counter()-start, 3))
        self.last_inference=dict(details,phase='validation')
        eos_ids = eos if isinstance(eos, list) else [eos]
        ended=bool(ids) and ids[-1] in eos_ids
        details.update(ended_with_eos=ended,token_limit_reached=len(ids)>=max_tokens,
            finish_reason='eos' if ended else 'length' if len(ids)>=max_tokens else 'no_eos',
            last_token_ids=ids[-8:])
        if not ended:
            return None, dict(details,failure_kind='output_token_limit' if details['token_limit_reached'] else 'output_without_eos',
                error='Ausgabe ohne reguläres Ende; keine Bearbeitung.')
        try:
            decision = (self.contract.validate_for_request(text,raw) if hasattr(self.contract,'validate_for_request')
                        else self.contract.decode_semantic(raw))
        except (ValueError, TypeError) as error:
            return None, dict(details, error=str(error),failure_kind='output_validation_error')
        return decision, details


def reuse_loaded_interpreter(existing, payload):
    """Keep model/tensors, but use CURRENT inference code and schema constraints."""
    engine=ColabInterpreter(payload)
    if existing.metadata.get('model')!=engine.model_id or existing.metadata.get('model_revision')!=engine.model_revision:
        raise ValueError('Ein anderes Modell ist geladen. Bitte eine passende Sitzung verwenden.')
    for attribute in ('model','tokenizer','tokenizer_data','metadata'):
        if not hasattr(existing,attribute):
            raise ValueError('Geladene Laufzeit ist unvollständig: '+attribute)
        setattr(engine,attribute,getattr(existing,attribute))
    engine.metadata=dict(engine.metadata,prompt_version=payload['prompt_version'])
    engine.metadata['grammar_policy']=payload.get('grammar_policy','legacy')
    if callable(getattr(engine.model,'set_attn_implementation',None)):
        attention=configure_attention()
        engine.model.set_attn_implementation(attention)
        engine.metadata['attention_implementation']=attention
    engine.metadata['generation_policy']='explicit-greedy-v1'
    if 'settings' in engine.metadata:
        engine.metadata['settings']=dict(engine.metadata['settings'],
            do_sample=False,use_model_defaults=False,num_beams=1,temperature=1.,top_p=1.,top_k=None,
            n_ctx=engine.n_ctx,max_tokens=engine.max_tokens)
    return engine


def retire_previous_bundle(root, namespace, modules=None):
    """Retire known notebook code, keeping loaded model tensors for safe rebinding.

    Never discard modules from an unrelated checkout. Stop the text service
    before changing class definitions; don't interrupt a running widget edit.
    """
    import sys
    root=Path(root).resolve()
    modules=sys.modules if modules is None else modules
    outdated=[]
    for name,module in list(modules.items()):
        if not name.startswith('src.') or not getattr(module,'__file__',None):continue
        path=Path(module.__file__).resolve()
        if path.is_relative_to(root):continue
        if not path.is_relative_to(root.parent):
            raise RuntimeError('Projektcode aus einem anderen Ordner ist geladen. Bitte eine frische Laufzeit verwenden.')
        previous=root.parent/path.relative_to(root.parent).parts[0]
        if not (previous/'bundle_manifest.json').is_file():
            raise RuntimeError('Unbekannte Projektquelle. Bitte eine frische Laufzeit verwenden.')
        outdated.append(name)
    if not outdated:return False
    editor=namespace.get('editor')
    if editor is not None:
        task=getattr(editor,'task',None)
        if task is not None and not task.done():
            raise RuntimeError('Eine Bildbearbeitung läuft noch. Vor dem Codewechsel bitte deren Ende abwarten.')
        editor.close()
    service=namespace.get('llm_service')
    if service is not None:
        service.shutdown();service.server_close()
        namespace['llm_service']=None
    for name in list(modules):
        if name=='src' or name.startswith('src.'):modules.pop(name)
    print('Älteren Notebook-Code abgelöst. Geladene Modellgewichte bleiben für die nächste Zelle erhalten.',flush=True)
    return True


def save_report(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix+'.tmp')
    partial.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    partial.replace(path)


def run_benchmark(engine, payload, output):
    """Evaluate unchanged cases, retaining raw answers and an incremental report."""
    contract_for(payload)
    cases = json.loads(payload['cases_source'])
    report = dict(engine.metadata, created_utc=datetime.now(timezone.utc).isoformat(),
        prompt_version=payload['prompt_version'],
        system_prompt_sha256=digest(payload['system_prompt']),
        grammar_sha256=digest(json.dumps(payload['schema'], sort_keys=True)),
        cases_sha256=digest(payload['cases_source']),
        runtime_sha256=payload['runtime_sha256'],
        contract_sha256=digest(payload['contract_source']), results=[])
    # Create a distinct report before inference; interrupted runs remain recognizable.
    save_report(report, output)
    for case in cases:
        start = time.perf_counter()
        record = dict(case)
        try:
            decision, details = engine.interpret(case['text'])
            record.update(details)
            if decision is None:
                record.update(passed=False, unsafe_edit=False)
                record.setdefault('error', 'Keine gültige Modellentscheidung.')
            else:
                actual = engine.contract.signature(decision)
                record.update(decision=decision, actual=actual, passed=actual == case['expected'],
                    unsafe_edit=case['expected'][0].startswith(('clarify.', 'noop.'))
                                and decision['status'] == 'edit')
        except (ValueError, RuntimeError, OSError) as error:
            record.update(passed=False, error=str(error), unsafe_edit=False)
        record['seconds'] = round(time.perf_counter()-start, 3)
        report['results'].append(record)
        report['summary'] = dict(total=len(report['results']),
            passed=sum(r['passed'] for r in report['results']),
            unsafe_edits=sum(r['unsafe_edit'] for r in report['results']),
            errors=sum('error' in r for r in report['results']))
        report['complete'] = len(report['results']) == len(cases)
        save_report(report, output)
        print(f"{len(report['results']):02}/{len(cases)} {case['id']}: "
              + ('OK' if record['passed'] else 'FEHLER')
              + ' '+json.dumps(record.get('actual', record.get('error')), ensure_ascii=False), flush=True)
        if 'out of memory' in record.get('error', '').lower():
            print('GPU-Speicher erschöpft; Lauf beendet. Teilbericht bleibt erhalten.', flush=True)
            break
    return report


def comparison_markdown(payload, report):
    lines = ['| Modell | Exakt korrekt | Bearbeitung statt Rückfrage/Keine Änderung | Laufzeitfehler |',
             '| --- | ---: | ---: | ---: |']
    for item in [*payload['baselines'], report]:
        summary = item.get('summary', dict(total=0, passed=0, unsafe_edits=0, errors=0))
        lines.append(f"| {item['model']} | {summary['passed']}/{summary['total']} | "
                     f"{summary['unsafe_edits']} | {summary['errors']} |")
    lines += ['', 'Nur vollständige Läufe vergleichen. Identische Fälle und Prompttexte; '
              'Quantisierung, Chat-Template, GPU und Grammatik-Backend unterscheiden sich. '
              'Kein isolierter Nachweis des Effekts der Modellgröße.']
    return '\n'.join(lines)

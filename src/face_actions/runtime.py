"""Qwen runtime with actual CUDA memory measurements, no local model fallback."""
from src.llm_edit.colab_runtime import ColabInterpreter,reuse_loaded_interpreter
from .contract import PROTOCOL


def memory_snapshot():
    import torch
    if not torch.cuda.is_available():return dict(cuda_available=False)
    free,total=torch.cuda.mem_get_info()
    return dict(cuda_available=True,device=torch.cuda.get_device_name(0),free_bytes=free,total_bytes=total,
        allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())


class ActionInterpreter(ColabInterpreter):
    dialogue_protocol=PROTOCOL

    def interpret(self,text):
        import torch
        torch.cuda.reset_peak_memory_stats()
        before=memory_snapshot()
        try:decision,details=super().interpret(text)
        finally:self.last_memory=dict(before=before,after=memory_snapshot())
        return decision,dict(details,gpu_memory_before=before,gpu_memory_after=memory_snapshot())


def load_engine(payload,existing=None):
    if existing is not None and getattr(existing,'model',None) is not None:
        rebound=reuse_loaded_interpreter(existing,payload)
        engine=ActionInterpreter(payload)
        for attribute in ('model','tokenizer','tokenizer_data','metadata'):
            setattr(engine,attribute,getattr(rebound,attribute))
    else:engine=ActionInterpreter(payload).load()
    engine.metadata=dict(engine.metadata,gpu_memory=memory_snapshot(),
        model_memory_bytes=engine.model.get_memory_footprint(),protocol=PROTOCOL)
    return engine

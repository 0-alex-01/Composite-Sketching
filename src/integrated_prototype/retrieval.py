"""Local gallery and semantic search share the same full-resolution image source."""
from pathlib import Path
from uuid import uuid4
from src.data_pipeline.prepare import load_manifest
from src.data_pipeline.embeddings import SearchIndex


class StartingFaces:
    def __init__(self,prepared='.cache/ffhq',index='.cache/ffhq-index'):
        self.prepared=Path(prepared);self.index_path=Path(index)
        self.index=None;self.paths={};self.result=None
        self.remote=None

    def connect(self,url,token):
        from src.face_retrieval.remote import RemoteRetrieval
        from src.data_pipeline.search_service import PROTOCOL
        remote=RemoteRetrieval(url,token)
        if remote.request('/health').get('service')!=PROTOCOL:raise ValueError('Falscher Suchdienst. ffhq_incremental_colab.ipynb verwenden.')
        self.remote=remote

    def search(self,text='',*,offset=0,browse=False):
        if type(offset) is not int or offset<0:raise ValueError('Ungültige Ergebnisseite.')
        if browse:
            try:manifest=load_manifest(self.prepared)
            except OSError as error:raise ValueError('Bildbestand zuerst mit python -m src.data_pipeline prepare aufbereiten.') from error
            images=[r for r in manifest['images'] if r['status']=='accepted']
            rows=[dict(id=r['id'],relative_path=r['relative_path']) for r in images[offset:offset+5]]
            result=dict(query='',total=len(images),offset=offset,results=rows,mode='browse',
                        label='Geprüfter Bildbestand · manuelle Auswahl ohne Ähnlichkeitssuche')
            root=Path(manifest['root']).resolve()
            paths={r['id']:(root/r['relative_path']).resolve() for r in rows}
            if any(not p.is_relative_to(root) for p in paths.values()):raise ValueError('Ungültiger Bildpfad im Manifest.')
        elif self.remote is not None:
            manifest=load_manifest(self.prepared)
            local={r['id']:r for r in manifest['images'] if r['status']=='accepted'}
            result=self.remote.request('/search',dict(text=text,offset=offset))
            if not isinstance(result.get('results'),list) or len(result['results'])>5:raise ValueError('Ungültige Suchantwort.')
            root=Path(manifest['root']).resolve();paths={}
            for item in result['results']:
                row=local.get(item.get('id'))
                if row is None or row['sha256']!=item.get('sha256'):raise ValueError('Colab-Index und lokaler Bildbestand stimmen nicht überein. Beide inkrementell aktualisieren.')
                path=(root/row['relative_path']).resolve()
                if not path.is_relative_to(root):raise ValueError('Ungültiger lokaler Bildpfad.')
                paths[row['id']]=path
            result.update(mode='semantic',label='Passende Startbilder · '+result['model']+' (Colab)')
        else:
            if self.index is None:
                try:self.index=SearchIndex(self.index_path)
                except OSError as error:raise ValueError('Semantischer Suchindex fehlt. Zuerst Embeddings erstellen; der Bildbestand ist schon manuell durchsuchbar.') from error
            manifest=load_manifest(self.prepared)
            if self.index.index.get('dataset_fingerprint')!=manifest['fingerprint']:
                raise ValueError('Suchindex ist veraltet. Nach dem Qualitätsimport den inkrementellen Embedding-Befehl erneut ausführen.')
            if Path(self.index.index['root']).resolve()!=Path(manifest['root']).resolve():
                raise ValueError('Suchindex gehört zu einem anderen Datenroot. Index neu binden oder passend aufbauen.')
            result=self.index.search(text,top_k=5,offset=offset)
            result.update(mode='semantic',label='Passende Startbilder · '+result['model'])
            paths={r['id']:self.index.path(r['id']) for r in result['results']}
        ticket=uuid4().hex
        self.paths=paths;self.result=dict(result,ticket=ticket)
        return self.result

    def choose(self,ident,ticket):
        if self.result is None or self.result['ticket']!=ticket or ident not in self.paths:raise ValueError('Suchauswahl ist veraltet. Erneut suchen.')
        return self.paths[ident]

    def release(self):
        # The selected full-resolution image needs no live retrieval encoder.
        # Give memory back before segmentation or a local language model loads.
        if self.index is not None and self.index.encoder is not None:
            self.index.encoder=None
            import gc
            gc.collect()
            import sys
            torch=sys.modules.get('torch')
            if torch is not None and torch.cuda.is_available():torch.cuda.empty_cache()

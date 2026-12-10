"""Notebook widgets; model interpretation and image execution live elsewhere."""
import base64
from html import escape
from io import BytesIO
import json

from .session import IntegratedSession


def launch(session=None, *, colab=False):
    import ipywidgets as w
    from IPython.display import display

    session = session if session is not None else IntegratedSession()
    upload = w.FileUpload(accept='image/*', multiple=False, description='Bild laden')
    prompt = w.Textarea(placeholder='Zum Beispiel: Die Nase etwas schmaler.',
                        layout=w.Layout(width='100%', height='75px'))
    prepare = w.Button(description='Wunsch vorbereiten', button_style='primary')
    apply = w.Button(description='Änderung anwenden', button_style='success', disabled=True)
    review = w.Checkbox(description='Angezeigte Maske geprüft', value=False, indent=False)
    status = w.HTML('Bild laden und einen Änderungswunsch eingeben.')
    original, current = w.Image(format='png'), w.Image(format='png')
    for widget in (original, current):
        widget.layout = w.Layout(max_width='100%', max_height='450px', object_fit='contain')
    mask_view = w.Image(format='png', layout=w.Layout(max_width='100%', max_height='250px'))
    transcript, steps, export_link = w.HTML(), w.HTML(), w.HTML()
    inspector = w.Textarea(disabled=True, layout=w.Layout(width='100%', height='220px'))
    raw = w.Textarea(placeholder='Validierten face-actions-Auftrag als JSON einfügen',
                     layout=w.Layout(width='100%', height='120px'))
    raw_prepare = w.Button(description='JSON vorbereiten')
    mask_upload = w.FileUpload(accept='.png', multiple=False, description='Eigene Maske')
    from src.appearance.packages import PRESETS
    manual_region = w.Dropdown(options=['hair', 'beard', 'custom', 'skin', 'iris'], description='Bereich')
    manual_operation = w.Dropdown(options=list(PRESETS), value='hairstyle', description='Operation')
    manual_prompt = w.Textarea(value=PRESETS['hairstyle'], description='Bildprompt',
                              layout=w.Layout(width='100%'))
    manual_prepare = w.Button(description='Inpainting vorbereiten')
    qwen_url, gpu_url = w.Text(description='Qwen-URL'), w.Text(description='SDXL-URL')
    qwen_token, gpu_token = w.Password(description='Qwen-Code'), w.Password(description='SDXL-Code')
    connect_qwen, connect_gpu = w.Button(description='Qwen verbinden'), w.Button(description='SDXL verbinden')
    local_gpu = w.Button(description='Lokale CUDA-Pipeline wählen')
    connection_status = w.HTML('Noch keine Modellverbindung eingerichtet.')
    undo, redo, reset = [w.Button(description=label) for label in ('Zurück', 'Wiederholen', 'Original')]
    export = w.Button(description='PNG exportieren')
    controls = [prepare, apply, undo, redo, reset, export, raw_prepare, manual_prepare, connect_qwen, connect_gpu, local_gpu]

    def uploaded_mask():
        if not mask_upload.value:
            return None
        from PIL import Image
        entry = next(iter(mask_upload.value.values())) if isinstance(mask_upload.value, dict) else mask_upload.value[0]
        with Image.open(BytesIO(bytes(entry['content']))) as image:
            return image.copy()

    def png(image):
        stream = BytesIO()
        image.save(stream, format='PNG')
        return stream.getvalue()

    def refresh():
        if session.history:
            original.value, current.value = png(session.original), png(session.current)
        pending = session.pending
        apply.disabled = pending is None
        mask = None if pending is None else pending['mask']
        mask_view.value = b'' if mask is None else png(mask)
        review.layout.display = 'none' if mask is None else ''
        transcript.value = '<br>'.join('<b>' + ('Du' if row['role'] == 'user' else 'Assistent') +
            ':</b> ' + escape(row['content']) for row in session.dialogue)
        steps.value = '<b>Angewendete Änderungen</b><ol>' + ''.join(
            '<li>' + escape(' / '.join(str(value) for value in (
                decision['action']['tool'], decision['action']['region'], decision['action']['operation']))) + '</li>'
            for decision in session.transformations) + '</ol>'
        inspector.value = json.dumps(dict(revision=session.revision, plan=None if pending is None else pending['plan'],
            interpretation=session.last_details), ensure_ascii=False, indent=2)
        undo.disabled = not session.history or session.cursor == 0
        redo.disabled = not session.history or session.cursor + 1 == len(session.history)
        reset.disabled = not session.history or session.cursor == 0
        export.disabled = not session.history

    def run(function):
        for control in controls:
            control.disabled = True
        upload.disabled = True
        status.value = '⏳ Verarbeitung läuft …'
        try:
            function()
            status.value = 'Bereit. Ergebnis beziehungsweise vorbereiteten Auftrag prüfen.'
        except Exception as error:
            status.value = '<b>Fehler:</b> ' + escape(str(error))
        finally:
            for control in controls:
                control.disabled = False
            upload.disabled = False
            refresh()

    def load(change):
        if upload.value:
            entry = next(iter(upload.value.values())) if isinstance(upload.value, dict) else upload.value[0]
            def operation():
                session.load(bytes(entry['content']))
                review.value = False
                export_link.value = ''
            run(operation)

    def interpret():
        review.value = False
        session.interpret(prompt.value)

    def connect(kind):
        if kind == 'qwen':
            from src.face_actions.remote import RemoteActions
            session.engine = RemoteActions(qwen_url.value, qwen_token.value).connect()
            qwen_token.value = ''
        else:
            from src.appearance.remote_inpainting import RemoteInpainter
            session.tools.inpainter = RemoteInpainter(gpu_url.value, gpu_token.value).connect()
            gpu_token.value = ''
        connection_status.value = escape(kind.upper()) + ' verbunden.'

    def choose_local():
        from src.appearance.inpainting import SdxlInpainter
        session.tools.inpainter = SdxlInpainter()
        connection_status.value = 'Lokale CUDA-Pipeline gewählt; Modell lädt erst bei Anwendung.'

    def export_png():
        path = session.export(session.workspace / 'export.png')
        if colab:
            from google.colab import files
            files.download(str(path))
            export_link.value = 'PNG-Download gestartet. Das JSON-Protokoll liegt neben dem PNG im Sitzungsordner.'
            return
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        export_link.value = f'<a download="result.png" href="data:image/png;base64,{encoded}">PNG herunterladen</a>'

    def manual_inpainting():
        mask = uploaded_mask()
        if mask is None:
            raise ValueError('Für manuelles Inpainting eine Graustufen-PNG-Maske hochladen.')
        review.value = False
        session.prepare_inpainting(region=manual_region.value, operation=manual_operation.value,
                                   prompt=manual_prompt.value, mask=mask)

    manual_operation.observe(lambda change: setattr(manual_prompt, 'value', PRESETS[change['new']]), names='value')

    upload.observe(load, names='value')
    prepare.on_click(lambda _: run(interpret))
    apply.on_click(lambda _: run(lambda: session.apply(reviewed=review.value,
        progress=lambda message: setattr(status, 'value', escape(message)))))
    raw_prepare.on_click(lambda _: run(lambda: (setattr(review, 'value', False),
        session.prepare(json.loads(raw.value), mask=uploaded_mask()))))
    manual_prepare.on_click(lambda _: run(manual_inpainting))
    for button, action in ((undo, 'undo'), (redo, 'redo'), (reset, 'reset')):
        button.on_click(lambda _, action=action: run(lambda: (session.control(action), setattr(review, 'value', False))))
    connect_qwen.on_click(lambda _: run(lambda: connect('qwen')))
    connect_gpu.on_click(lambda _: run(lambda: connect('gpu')))
    local_gpu.on_click(lambda _: run(choose_local))
    export.on_click(lambda _: run(export_png))
    connections = w.Accordion(children=[w.VBox([qwen_url, qwen_token, connect_qwen, gpu_url, gpu_token,
        connect_gpu, local_gpu, connection_status])], selected_index=None)
    connections.set_title(0, 'Verbindungen')
    developer = w.Accordion(children=[w.VBox([inspector, raw, mask_upload, raw_prepare,
        w.HTML('<b>Vorhandenes manuelles Inpainting</b>'), manual_region,
        manual_operation, manual_prompt, manual_prepare])], selected_index=None)
    developer.set_title(0, 'Entwickleransicht: Auftrag und Diagnose')
    images = w.HBox([w.VBox([w.HTML('<b>Original</b>'), original], layout=w.Layout(width='50%')),
                     w.VBox([w.HTML('<b>Aktueller Stand</b>'), current], layout=w.Layout(width='50%'))])
    refresh()
    model_controls = w.HTML('Qwen und SDXL laufen direkt in dieser Colab-Sitzung und laden bei Bedarf.') if colab else connections
    ui = w.VBox([w.HTML('<h2>Gesicht bearbeiten</h2>'), upload, images, prompt, prepare,
        transcript, mask_view, review, apply, status, w.HBox([undo, redo, reset, export]),
        export_link, steps, model_controls, developer])
    display(ui)
    return session

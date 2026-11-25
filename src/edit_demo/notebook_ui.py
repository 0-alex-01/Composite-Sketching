"""Notebook-native controls; no public server, tunnel or polling service."""
import asyncio
from html import escape
from io import BytesIO
import json
import time

from PIL import Image, ImageOps
from .diagnostics import diagnostic_archive, error_details


def preview_bytes(image):
    preview = ImageOps.contain(image, (480, 480))
    output = BytesIO()
    preview.save(output, format='PNG')
    return output.getvalue()


class NotebookEditor:
    def __init__(self, session, *, widget_upload=True):
        import ipywidgets as widgets
        self.session = session
        self.busy = False
        self.task = None
        self.closed = False
        self.last_error = None
        self.widget_upload = widget_upload
        self.upload = (widgets.FileUpload(accept='.png,.jpg,.jpeg,.webp', multiple=False,
                                          description='Bild auswählen') if widget_upload else
                       widgets.HTML('Für ein anderes Bild diese Oberflächenzelle erneut ausführen.'))
        self.text = widgets.Textarea(placeholder='Zum Beispiel: Nase leicht schmaler',
                                    rows=2, layout=widgets.Layout(width='100%'))
        self.apply_button = widgets.Button(description='Änderung anwenden', button_style='primary', disabled=True)
        self.download_button = widgets.Button(description='Ergebnis herunterladen', disabled=True)
        self.diagnose_button = widgets.Button(description='Diagnose herunterladen')
        self.message = widgets.HTML('Bitte zuerst ein Bild hochladen.')
        self.original_view = widgets.Image(format='png', layout=widgets.Layout(max_width='480px', width='100%'))
        self.result_view = widgets.Image(format='png', layout=widgets.Layout(max_width='480px', width='100%'))
        self.original_view.layout.display = 'none'
        self.result_view.layout.display = 'none'
        self.details = widgets.Output()
        self.feedback = widgets.Output()
        details_box = widgets.Accordion(children=[self.details], selected_index=None)
        details_box.set_title(0, 'Verstandene Anweisung und Laufzeiten')
        columns = widgets.HBox([
            widgets.VBox([widgets.HTML('<b>Original</b>'), self.original_view],
                         layout=widgets.Layout(width='50%')),
            widgets.VBox([widgets.HTML('<b>Letztes bearbeitetes Ergebnis</b>'), self.result_view],
                         layout=widgets.Layout(width='50%'))], layout=widgets.Layout(width='100%'))
        self.widget = widgets.VBox([
            widgets.HTML('<h3>Gesichtsmerkmale per Text bearbeiten</h3>'
                '<p>Bild auswählen, eine Änderung beschreiben und anwenden. '+
                ('Weitere Änderungen beziehen sich auf das aktuelle Ergebnis. /undo, /reset und /cancel sind möglich.</p>'
                 if getattr(session,'iterative',False) else 'Jede Änderung bezieht sich auf das Original.</p>')+
                '<p>Bereiche: Nase, Augen, Augenbrauen, Lippen und Mund. '
                'Links und rechts beziehen sich auf die Bildansicht.</p>'),
            self.upload, self.text, widgets.HBox([self.apply_button, self.download_button]),
            self.message, self.feedback, columns, details_box, self.diagnose_button])
        if self.widget_upload:
            self.upload.observe(self._uploaded, names='value')
        self.apply_button.on_click(self._clicked)
        self.download_button.on_click(self._download)
        self.diagnose_button.on_click(self._diagnose)
        if self.session.original is not None:
            self._show_original(self.session.original)
        self._set_busy(False)

    def _set_busy(self, value):
        self.busy = value
        if self.widget_upload:
            self.upload.disabled = value
        self.text.disabled = value
        self.apply_button.disabled = value or self.session.original is None
        self.download_button.disabled = value or self.session.last_edit is None

    def _message(self, text):
        self.message.value = escape(text).replace('\n', '<br>')

    def _record_error(self, error, source):
        self.last_error = error_details(error, source)
        if hasattr(self.session, 'record_error'):
            self.session.record_error(error, source)
        with self.feedback:
            print('FEHLER:', source, type(error).__name__, str(error), flush=True)
            print(self.last_error['traceback'], flush=True)

    def _uploaded(self, change):
        if self.busy or self.closed or not change['new']:
            return
        try:
            values = change['new']
            file = next(iter(values.values())) if isinstance(values, dict) else values[0]
            name = file.get('name') or file.get('metadata', {}).get('name', 'image')
            self.load_image(file['content'], name)
        except Exception as error:
            self._message('Bild konnte nicht geladen werden: '+str(error))
            self._record_error(error, 'upload_callback')
        finally:
            self._set_busy(False)

    def _show_original(self, image):
        self.original_view.value = preview_bytes(image)
        self.original_view.layout.display = ''
        self.result_view.value = b''
        self.result_view.layout.display = 'none'
        self.details.clear_output()
        self.feedback.clear_output()
        self._message('Bild geladen. Welche einzelne Änderung möchtest du vornehmen?')

    def load_image(self, content, filename='image'):
        """Also accepts bytes from Colab's native files.upload(), independently of widget events."""
        if self.busy:
            raise ValueError('Bitte die laufende Änderung abwarten, bevor ein neues Bild geladen wird.')
        if self.closed:
            raise ValueError('Diese Oberfläche ist geschlossen. Bitte die aktuelle Oberfläche verwenden.')
        image = self.session.set_image(bytes(content), filename)
        self._show_original(image)
        self._set_busy(False)
        return image

    def _clicked(self, _):
        if self.busy or self.closed:
            return
        text = self.text.value.strip()
        if not text:
            self._message('Bitte einen Änderungswunsch eingeben.')
            return
        self._set_busy(True)
        self.last_error = None
        self.feedback.clear_output()
        self._message('Dein Wunsch wird verarbeitet …')
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Some notebook frontends dispatch widget callbacks outside the asyncio loop.
            asyncio.run(self._apply(text))
        else:
            self.task = loop.create_task(self._apply(text))

    def show_outcome(self, outcome):
        """Use the same result presentation for direct cells and button requests."""
        restored = self.session.last_edit if outcome['status']=='control' else None
        if outcome['status'] == 'edited' or restored:
            with Image.open((restored or outcome)['result']) as image:
                self.result_view.value = preview_bytes(image.convert('RGB'))
            self.result_view.layout.display = ''
            self._message(outcome['message'])
        else:
            self._message(outcome['message']+'\nEs wurde kein Bild geändert.')
            if outcome['status']=='control' and outcome.get('action') in ('reset','undo'):
                self.result_view.value=b''
                self.result_view.layout.display='none'
        with self.details:
            self.details.clear_output(wait=True)
            print(json.dumps(dict(text=outcome.get('text'), decision=outcome.get('decision'),
                                  timings=outcome.get('timings'),dialogue=outcome.get('dialogue')), ensure_ascii=False, indent=2))

    async def _apply(self, text):
        started = time.perf_counter()
        worker = asyncio.create_task(asyncio.to_thread(self.session.apply, text))
        labels = dict(llm='Dein Textwunsch wird verstanden', validate='Die Anweisung wird geprüft',
            landmarks_start='Die Gesichtserkennung wird vorbereitet',
            landmarks_detect='Die Gesichtsmerkmale werden erkannt',
            landmarks_map='Die Bildbearbeitung wird vorbereitet',
            warp='Das Bild wird bearbeitet und gespeichert', save='Das Ergebnis wird gespeichert')
        processing_finished = False
        try:
            while not worker.done():
                progress = getattr(self.session, 'progress', {})
                label = labels.get(progress.get('phase'), 'Dein Wunsch wird verarbeitet')
                self._message(f'{label} … ({time.perf_counter()-started:.0f} Sekunden)')
                await asyncio.wait({worker}, timeout=.5)
            outcome = await worker
            processing_finished = True
            self.show_outcome(outcome)
        except Exception as error:
            # Show callback errors in the notebook instead of silently swallowing them.
            self._message('Die Änderung konnte nicht abgeschlossen werden: '+str(error))
            self._record_error(error, 'result_display' if processing_finished else 'processing_callback')
        finally:
            if worker.done():
                self._set_busy(False)
            else:
                # Cancelling the UI task does not stop GPU/CPU work in its thread.
                # Keep controls locked until that work has actually finished.
                worker.add_done_callback(lambda _: self._set_busy(False))

    def _download(self, _):
        if self.busy or self.closed:
            return
        try:
            path = self.session.result_archive()
            try:
                from google.colab import files
                files.download(str(path))
            except ImportError:
                from IPython.display import FileLink, display
                with self.details:
                    display(FileLink(str(path)))
        except (ValueError, OSError) as error:
            self._message(str(error))
            self._record_error(error, 'result_download')

    def _diagnose(self, _):
        # Intentionally available even while inference is running.
        try:
            path = diagnostic_archive(self.session, self)
            with self.feedback:
                print('Diagnose-ZIP:', path, flush=True)
            try:
                from google.colab import files
                files.download(str(path))
            except ImportError:
                from IPython.display import FileLink, display
                with self.feedback:
                    display(FileLink(str(path)))
        except Exception as error:
            self._record_error(error, 'diagnostic_download')

    def display(self):
        from IPython.display import display
        display(self.widget)
        return self

    def close(self):
        if self.closed:
            return
        if self.busy:
            raise ValueError('Bitte die laufende Änderung abwarten, bevor die Oberfläche neu gestartet wird.')
        if self.widget_upload:
            self.upload.unobserve(self._uploaded, names='value')
            self.upload.disabled = True
        self.apply_button.on_click(self._clicked, remove=True)
        self.download_button.on_click(self._download, remove=True)
        self.diagnose_button.on_click(self._diagnose, remove=True)
        self.apply_button.disabled = self.download_button.disabled = True
        self.diagnose_button.disabled = True
        self.widget.close()
        self.closed = True

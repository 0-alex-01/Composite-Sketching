"""Inspect automatic points before opening an existing warping preview."""
from .export import feature_overlay, raw_overlay

LABELS={'eyes':'Augen', 'eyebrows':'Augenbrauen', 'nose':'Nase (Schätzung)',
        'lips':'Lippen gemeinsam', 'upper_lip':'Oberlippe', 'lower_lip':'Unterlippe', 'mouth':'Mundinnenraum'}


def choose_image():
    import tkinter as tk
    from tkinter import filedialog
    from .model import ROOT
    root=tk.Tk(); root.withdraw()
    try:
        return filedialog.askopenfilename(parent=root,title='Bild für automatische Landmarken auswählen',
            initialdir=str(ROOT/'data'/'segmentation_test'),
            filetypes=[('Bilder','*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff'),('Alle Dateien','*.*')])
    finally:
        root.destroy()


def review(image, detection, annotations, failures, initial_side='both'):
    import matplotlib.pyplot as plt
    from matplotlib.widgets import RadioButtons, Button
    from src.warping.common.preview import region_box
    from src.warping.eyes.preview import eye_box
    fig,axes=plt.subplots(1,2,figsize=(15,9))
    fig.subplots_adjust(bottom=.25,top=.90)
    fig.suptitle('Automatische Schätzpunkte prüfen. Nase: Mesh-Näherung; verdeckte Strukturen können unzuverlässig sein.')
    axes[0].imshow(raw_overlay(image,detection['pixel_xy'])); axes[0].set_title('MediaPipe: 478 Punkte')
    artist=axes[1].imshow(image)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    state={'feature':next(iter(annotations),None),'accepted':False,'side':'both'}
    available={LABELS[key]:key for key in annotations}
    radio=RadioButtons(fig.add_axes([.03,.025,.22,.19]),list(available)) if available else None
    status=fig.text(.28,.18,'',fontsize=10,wrap=True)
    side_labels={'Beide':'both','Bildlinks':'image-left','Bildrechts':'image-right'}
    side_ax=fig.add_axes([.29,.025,.17,.13])
    side_ax.set_visible(False)
    side_radio=RadioButtons(side_ax,list(side_labels))

    def choose_side(label):
        state['side']=side_labels[label]
    side_radio.on_clicked(choose_side)

    def switch(label):
        key=available[label]; state['feature']=key; regions=annotations[key]
        paired=key in ('eyes','eyebrows')
        side_ax.set_visible(paired)
        selected='both' if len(regions)==2 else next(iter(regions))
        if paired:
            if initial_side in regions:
                selected=initial_side
            side_radio.set_active(list(side_labels.values()).index(selected))
        artist.set_data(feature_overlay(image,key,regions))
        box=eye_box(regions,image.size) if key=='eyes' else region_box(regions,image.size)
        axes[1].set_xlim(box[0],box[2]); axes[1].set_ylim(box[3],box[1])
        axes[1].set_title(LABELS[key]+' – Punkte und Reihenfolge kontrollieren')
        rejected=failures.get(key,{})
        message='Im Warping werden diese Punkte übernommen; die Formregler starten neutral.'
        if rejected:
            message='Nicht exportierte Regionen: '+', '.join(rejected)+'. Nur gültige Bildseiten können gestartet werden.'
        if key=='nose':
            message='Nasenlochzentren sind angenähert. Bei falscher Lage den manuellen Naseneditor verwenden.'
        status.set_text(message)
        fig.canvas.draw_idle()

    def accept(_):
        if state['feature'] is not None:
            if state['feature'] in ('eyes','eyebrows'):
                names=('image-left','image-right') if state['side']=='both' else (state['side'],)
                if not set(names)<=set(annotations[state['feature']]):
                    status.set_text('Diese Bildseite wurde nicht gültig erkannt. Eine vorhandene Seite auswählen.')
                    fig.canvas.draw_idle()
                    return
            state['accepted']=True; plt.close(fig)

    start=Button(fig.add_axes([.55,.055,.25,.065]),'Im Warping testen')
    close=Button(fig.add_axes([.81,.055,.15,.065]),'Schließen')
    start.on_clicked(accept); close.on_clicked(lambda _:plt.close(fig))
    if available:
        radio.on_clicked(switch); switch(next(iter(available)))
    else:
        start.set_active(False)
        status.set_text('Keine passende Kontrollgeometrie exportiert. Fehlerbericht prüfen; manuell markieren.')
    plt.show()
    return (state['feature'],state['side']) if state['accepted'] else None

"""Native image/feature chooser before the existing manual landmark editors."""
from pathlib import Path

from PIL import Image, ImageOps


FEATURE_CHOICES = {
    'Nase': 'nose',
    'Lippen gemeinsam': 'lips',
    'Oberlippe': 'upper_lip',
    'Unterlippe': 'lower_lip',
    'Mundinnenraum': 'mouth',
    'Augen': 'eyes',
    'Augenbrauen': 'eyebrows',
    'Ohren': 'ears',
    'Gesichtskontur': 'face',
    'Hals': 'neck',
    'Haare': 'hair',
    'Kragenbereich': 'cloth',
    'Hintergrund / Schutzflächen': 'background',
}
SIDES = {'Beide': 'both', 'Bildlinks': 'image-left', 'Bildrechts': 'image-right'}
PAIRED = {'eyes', 'eyebrows', 'ears'}


def editor_options(image_path, feature, side='both', polygon_count=1):
    """Build a neutral manual-preview request, with no shape overrides."""
    if feature not in FEATURE_CHOICES.values():
        raise ValueError('Unbekannter Bereich.')
    options = ['--image', str(image_path)]
    if feature == 'background':
        if isinstance(polygon_count, bool) or not isinstance(polygon_count, int) or polygon_count < 1:
            raise ValueError('Mindestens eine Schutzfläche auswählen.')
        return options + ['--select', str(polygon_count)]
    if feature in PAIRED:
        if side not in SIDES.values():
            raise ValueError('Beide, Bildlinks oder Bildrechts auswählen.')
        options += ['--select', side]
    else:
        options += ['--select']
    return options + ['--preview']


def choose_edit():
    """Return (feature, options), or None on close; no images are changed here."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    root = tk.Tk()
    root.title('Warping – Bild und Bereich auswählen')
    root.minsize(640, 570)
    frame = ttk.Frame(root, padding=20)
    frame.pack(fill='both', expand=True)
    frame.columnconfigure(0, weight=1)
    path = tk.StringVar()
    feature = tk.StringVar(value='Nase')
    side = tk.StringVar(value='Beide')
    count = tk.StringVar(value='1')
    status = tk.StringVar(value='Wähle ein Bild mit gut sichtbarem Gesichtsbereich.')
    result = None

    ttk.Label(frame, text='1. Bild auswählen').grid(row=0, column=0, sticky='w')
    ttk.Entry(frame, textvariable=path, state='readonly').grid(row=1, column=0, sticky='ew', pady=(6, 10))
    preview = ttk.Label(frame, anchor='center', text='Noch kein Bild ausgewählt')
    preview.grid(row=2, column=0, columnspan=2, sticky='ew', pady=8)

    def browse():
        chosen = filedialog.askopenfilename(parent=root, title='Ausgangsbild auswählen',
            initialdir=str(Path(__file__).resolve().parents[2]/'data'/'segmentation_test'),
            filetypes=[('Bilder', '*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff'), ('Alle Dateien', '*.*')])
        if not chosen:
            return
        try:
            with Image.open(chosen) as opened:
                thumbnail = ImageOps.exif_transpose(opened).convert('RGB')
                thumbnail.thumbnail((540, 240))
            photo = ImageTk.PhotoImage(thumbnail, master=root)
        except (OSError, ValueError) as error:
            messagebox.showerror('Bild nicht lesbar', str(error), parent=root)
            return
        preview.configure(image=photo, text='')
        preview.image = photo
        path.set(chosen)
        start.configure(state='normal')
        status.set('Nach dem Start setzt du die Landmarken. Alle Formregler starten neutral.')

    ttk.Button(frame, text='Durchsuchen …', command=browse).grid(row=1, column=1, padx=(10, 0), pady=(6, 10))
    ttk.Label(frame, text='2. Bereich auswählen').grid(row=3, column=0, sticky='w', pady=(12, 6))
    area = ttk.Combobox(frame, textvariable=feature, values=list(FEATURE_CHOICES), state='readonly')
    area.grid(row=4, column=0, columnspan=2, sticky='ew')
    side_frame = ttk.Frame(frame)
    ttk.Label(side_frame, text='Bildseite:').pack(side='left', padx=(0, 12))
    for label in SIDES:
        ttk.Radiobutton(side_frame, text=label, variable=side, value=label).pack(side='left', padx=6)
    count_frame = ttk.Frame(frame)
    ttk.Label(count_frame, text='Anzahl Schutzflächen:').pack(side='left', padx=(0, 12))
    ttk.Spinbox(count_frame, from_=1, to=99, textvariable=count, width=6).pack(side='left')

    def update_area(*_):
        side_frame.grid_remove()
        count_frame.grid_remove()
        key = FEATURE_CHOICES[feature.get()]
        if key in PAIRED:
            side_frame.grid(row=5, column=0, columnspan=2, sticky='w', pady=12)
        elif key == 'background':
            count_frame.grid(row=5, column=0, columnspan=2, sticky='w', pady=12)
        if key == 'background':
            status.set('Schutzflächen umlaufend anklicken und jeweils mit Enter abschließen.')
        else:
            status.set('Landmarken setzen → Form im Plot ändern → Übernehmen zum Speichern.')

    feature.trace_add('write', update_area)
    ttk.Label(frame, textvariable=status, wraplength=580).grid(row=6, column=0, columnspan=2, sticky='w', pady=(16, 12))

    def accept():
        nonlocal result
        try:
            if not path.get() or not Path(path.get()).is_file():
                raise ValueError('Bitte ein vorhandenes Bild auswählen.')
            key = FEATURE_CHOICES[feature.get()]
            options = editor_options(path.get(), key, SIDES[side.get()],
                                     int(count.get()) if key == 'background' else 1)
        except (ValueError, KeyError) as error:
            messagebox.showerror('Auswahl prüfen', str(error), parent=root)
            return
        result = key, options
        root.destroy()

    buttons = ttk.Frame(frame)
    buttons.grid(row=7, column=0, columnspan=2, sticky='e', pady=8)
    ttk.Button(buttons, text='Abbrechen', command=root.destroy).pack(side='left', padx=8)
    start = ttk.Button(buttons, text='Landmarken setzen und bearbeiten', command=accept, state='disabled')
    start.pack(side='left')
    root.mainloop()
    return result

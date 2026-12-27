"""Capability answers grounded in the actual editor catalog, without image edits."""
import json

from src.landmarks.mapping import FEATURES as AUTOMATIC_FEATURES
from .catalog import CATALOG, TITLES
from .dialogue import mentioned_regions


PRIMARY = {
    'nose':('width','bridge_width','alar_width','tip_width','tip_lift'),
    'eyes':('size','width','opening','shift_y','spacing'),
    'eyebrows':('width','height','arch','tilt_deg','shift_y'),
    'lips':('width','upper_thickness','lower_thickness','opening','corner_lift'),
    'upper_lip':('upper_thickness','cupid_lift','cupid_width','upper_center_fullness'),
    'lower_lip':('lower_thickness','lower_center_fullness','left_fullness','right_fullness'),
    'mouth':('width','opening','corner_lift','shift_y'),
}
DISPLAY = {'shift_x':'Position nach links/rechts','shift_y':'Position nach oben/unten',
           'tilt_deg':'Neigung/Drehung'}
EXAMPLES = (
    ('nose','width','Die Nase leicht schmaler.'),
    ('eyes','size','Das bildrechte Auge mittel größer.'),
    ('eyebrows','arch','Den Bogen beider Augenbrauen leicht stärker.'),
    ('upper_lip','upper_thickness','Die Oberlippe leicht dicker.'),
    ('lower_lip','lower_thickness','Die Unterlippe deutlich dicker.'),
    ('mouth','width','Den Mund mittel schmaler.'),
    ('lips','opening','Den vorhandenen Lippenspalt leicht weiter öffnen.'),
)


def help_decision():
    decision=dict(status='help',instruction=None,reason='capabilities')
    raw=json.dumps(dict(action='help.capabilities',intensity='small',selection='all',
                        question='none',clarification=None))
    return decision,dict(raw=raw,source='capability_help',generation_seconds=0.)


def capabilities_text(text='', available=None, *, detected=False):
    available=tuple(AUTOMATIC_FEATURES if available is None else available)
    available=tuple(region for region in available if region in TITLES)
    requested=mentioned_regions(text)
    shown=[region for region in available if not requested or region in requested]
    lines=['Ich kann dir helfen, die Formmerkmale deines Phantombildes schrittweise anzupassen. '
           'Diese Hilfe verändert kein Bild.']
    missing=[TITLES[region] for region in requested if region not in available]
    if missing:
        lines.append('Hier derzeit nicht per Text verfügbar: '+', '.join(missing)+'.')
    if not shown and requested:shown=list(available)
    if shown:
        lines.append('Im aktuellen Bild verfügbare Änderungen:' if detected else 'Unterstützte Formänderungen:')
        for region in shown:
            names=[name for feature,name in CATALOG if feature==region]
            if not requested:names=[name for name in PRIMARY.get(region,tuple(names[:5])) if name in names]
            labels=[DISPLAY.get(name,CATALOG[(region,name)].label) for name in names]
            lines.append('• '+TITLES[region]+': '+', '.join(labels)+'.')
        if not requested:lines.append('Frage nach einem Bereich, z. B. „Was kann ich an der Nase ändern?“, für alle zugehörigen Möglichkeiten.')
    else:
        lines.append('Im aktuellen Bild ist noch kein bearbeitbarer Bereich verfügbar. Bitte wähle ein anderes gut sichtbares Gesicht.')
    examples=[example for region,name,example in EXAMPLES if region in shown and (region,name) in CATALOG][:3]
    if examples:
        lines.append('Beispiele zum Ausprobieren:\n'+'\n'.join('• „'+example+'“' for example in examples))
    lines.append('Beschreibe die Form, an die du dich erinnerst, mit einer Änderung pro Nachricht. '
                 'Nutze leicht, mittel oder stark. Links und rechts meinen die Bildansicht. '
                 'Nach einer erfolgreichen Änderung kannst du „noch etwas mehr“ sagen. '
                 'Mit dem Button „Letzter Schritt zurück“ oder /undo nimmst du den letzten Schritt zurück.')
    lines.append('Farbe und Hautstruktur werden hier nicht bearbeitet. Ein vorhandener Lippenspalt lässt sich skalieren; '
                 'eine einzelne Unterlippenhälfte separat zu öffnen wird nicht unterstützt.')
    if not detected:
        lines.append('Welche Bereiche sich in einem ausgewählten Bild bearbeiten lassen, hängt von der Gesichtserkennung ab.')
    return '\n\n'.join(lines)

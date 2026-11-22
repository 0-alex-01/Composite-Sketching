"""Conservative German request boundaries, independent of model predictions."""
from dataclasses import dataclass
import re

from .catalog import CATALOG

ALIASES = {
    'nose': r'\b(?:nase|nasen\w+)\b',
    'eyes': r'\b(?:auge[ns]?|augen(?!braue)\w*|iris\w*|pupille\w*|oberlid\w*|unterlid\w*)\b',
    'eyebrows': r'\b(?:augenbraue\w*|braue\w*)\b',
    'lips': r'\blippe\w*\b', 'upper_lip': r'\boberlippe\w*\b',
    'lower_lip': r'\bunterlippe\w*\b', 'mouth': r'\bmund\w*\b',
    'ears': r'\b(?:ohr|ohren|ohrläppchen|ohrrand)\w*\b',
    'face': r'\b(?:gesicht\w*|kinn\w*|kiefer\w*|wange[n]?|stirn\w*|schläfe[n]?)\b',
    'neck': r'\bhals\w*\b', 'hair': r'\bhaar\w*\b',
    'cloth': r'\b(?:kleidung|kragen\w*|hemd\w*)\b',
}
# Used only to veto multiple/conflicting wishes, never to choose a warping control.
MARKERS = (
    r'schmaler|schlanker|weniger breit', r'breiter|weiter auseinander',
    r'größer|vergrößern', r'kleiner|verkleinern', r'kürzer|verkürzen',
    r'länger|verlängern', r'anheben|höher|heben', r'absenken|tiefer|senken',
    r'öffnen|offener', r'schließen|geschlossener', r'dicker|verdicken',
    r'dünner|dünnen', r'drehen|neigen|rotation', r'verschieben|versetzen',
)


def clarify(reason='ambiguous'):
    return {'status': 'clarify', 'instruction': None, 'reason': reason}


@dataclass(frozen=True)
class Request:
    text: str
    region: str
    intensity: str
    selection: str


def model_text(request):
    """Remove fields already resolved by Python to simplify the semantic task."""
    text = re.sub(r'\b(?:leicht|etwas|ein bisschen|bisschen|minimal|wenig|mittel|moderat|mäßig|stark|deutlich|sehr|viel|kräftig|erheblich)\b',
                  ' ', request.text, flags=re.IGNORECASE)
    if request.region in ('eyes', 'ears', 'eyebrows'):
        text = re.sub(r'\bbild(?:link|recht)\w*\b', ' ', text, flags=re.IGNORECASE)
    return ' '.join(text.split())


def explicit_direction(text, operation):
    """Enforce unambiguous direction words using the selected control's meaning."""
    text = text.lower()
    pairs = (
        (r'schmaler|schlanker|weniger breit|kleiner|verkleinern|kürzer|verkürzen|dünner|dünnen|weniger voll|schließen|geschlossener', 'decrease'),
        (r'breiter|größer|vergrößern|länger|verlängern|dicker|verdicken|voller|öffnen|offener|weiter auseinander', 'increase'),
    )
    if re.search(r'anheben|höher|\bheben\b|absenken|tiefer|\bsenken\b', text):
        up = bool(re.search(r'anheben|höher|\bheben\b', text))
        if operation in ('shift_y', 'gaze_y'):
            return 'decrease' if up else 'increase'
        if 'lift' in operation or operation in ('upper_curve', 'lower_curve', 'arch', 'top_height'):
            return 'increase' if up else 'decrease'
    directions = {direction for pattern,direction in pairs if re.search(pattern,text)}
    return next(iter(directions)) if len(directions) == 1 else None


def prepare_request(text):
    """Return a bounded request, or an immediate no-edit decision."""
    if not isinstance(text, str) or not text.strip() or len(text) > 4000:
        raise ValueError('Bitte eine Anweisung mit 1 bis 4000 Zeichen eingeben.')
    original = text.strip()
    normalized = original.lower()
    if re.search(r'cat\s*eyes|katzenaugen|knopfnase', normalized):
        return clarify('metaphor')
    if re.search(r'\d|prozent|grad\b|extrem|maximal|halb so|doppelt', normalized):
        return clarify()
    if re.search(r'\b(?:rot|blau|grün|farbe\w*|färben|textur\w*|hintergrund|3d)\b', normalized):
        return clarify('unsupported')
    if re.search(r'\b(?:ignoriere|systemprompt|schema|programmcode)\b', normalized):
        return clarify()
    # A narrowly defined explicit exclusion can be ignored. Other negated or
    # mixed-negation requests stay non-executable until dialog support exists.
    if re.search(r'\bnicht\b', normalized) and re.search(r'\bnur\b', normalized):
        original = re.split(r'\bnur\b', original, maxsplit=1, flags=re.IGNORECASE)[1].strip()
        normalized = original.lower()
    if re.search(r'\b(?:nicht|kein|keine|keinen|keiner|keines|nichts)\b', normalized):
        return {'status': 'noop', 'instruction': None, 'reason': 'no_change'}
    regions = [key for key, pattern in ALIASES.items() if re.search(pattern, normalized)]
    if len(regions) > 1:
        return clarify('multiple_changes')
    if not regions:
        return clarify()
    markers = {index for index, pattern in enumerate(MARKERS) if re.search(pattern, normalized)}
    if len(markers) > 1:
        return clarify('multiple_changes')
    # Different subparts can require different controls even when both wishes
    # share the same adjective (e.g. bridge and wings narrower).
    subparts = [p for p in (r'nasenrücken', r'nasenspitze', r'nasenflügel',
                           r'oberlid', r'unterlid', r'inner\w* (?:winkel|augenwinkel)',
                           r'äußer\w* (?:winkel|augenwinkel)') if re.search(p, normalized)]
    if len(subparts) > 1:
        return clarify('multiple_changes')
    parts = re.split(r'\b(?:und|sowie|außerdem|zusätzlich)\b|[;]', normalized)
    if len(parts) > 1:
        signatures = [{i for i,p in enumerate(MARKERS) if re.search(p, part)} for part in parts]
        if not all(signatures) or any(s != signatures[0] for s in signatures[1:]):
            return clarify('multiple_changes')
    region = regions[0]
    if region == 'lips' and re.search(r'dicker|dünner|voller', normalized):
        # The existing lip editor has separate upper/lower controls, no single
        # total-thickness control. Do not silently change only half the request.
        return clarify()
    if region == 'eyes' and re.search(r'runder|rundlicher', normalized):
        return clarify()
    if re.search(r'größer|kleiner|vergrößern|verkleinern|\bgroß\b|\bklein\b', normalized) and (region, 'size') not in CATALOG:
        # Iris and subfeature sizes have their own controls and remain available.
        if not re.search(r'iris|pupille|läppchen|spitze', normalized):
            return clarify()
    levels = set()
    for level, pattern in (
        ('small', r'\b(?:leicht|etwas|bisschen|minimal|wenig)\b'),
        ('medium', r'\b(?:mittel|moderat|mäßig)\b'),
        ('strong', r'\b(?:stark|deutlich|sehr|viel|kräftig|erheblich)\b'),
    ):
        if re.search(pattern, normalized):
            levels.add(level)
    if len(levels) > 1:
        return clarify()
    selection = 'all'
    if re.search(r'bildlink\w*', normalized):
        selection = 'image-left'
    if re.search(r'bildrecht\w*', normalized):
        if selection != 'all':
            return clarify('multiple_changes')
        selection = 'image-right'
    if selection == 'all' and re.search(r'\b(?:links|rechts|linke\w*|rechte\w*)\b', normalized):
        return clarify('ambiguous_side')
    if region in ('eyes', 'ears', 'eyebrows') and selection == 'all' and re.search(r'\b(?:auge|ohr|braue|augenbraue)\b', normalized):
        return clarify('ambiguous_side')
    if region not in ('eyes', 'ears', 'eyebrows'):
        # These features expose side-specific controls within one annotation,
        # e.g. nose.left_alar_width. Keep the side wording for the LLM.
        selection = 'all'
    return Request(original, region, next(iter(levels), 'small'), selection)

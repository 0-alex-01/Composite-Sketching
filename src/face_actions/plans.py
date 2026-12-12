"""Deterministic adapters translate already validated intents into bounded jobs."""
from .contract import validate,LEVELS

COLORS={'black':'#24201e','dark_brown':'#493024','brown':'#795039','blond':'#c9ab69',
    'red':'#a44b2e','gray':'#8c8c88','white':'#dddcd4','blue':'#477ba1',
    'green':'#5c7951','hazel':'#8b7945'}
BEARDS={
    'full_beard':('all','A full beard covering both cheeks, chin and jaw, connected to a natural moustache.'),
    'moustache':('moustache','A natural moustache above the upper lip. Keep cheeks and chin clean-shaven.'),
    'goatee':('beard-only','A natural goatee on the chin only. Clean-shaven cheeks and upper lip, no moustache.'),
    'stubble':('all','A natural short three-day stubble beard on cheeks, chin, jaw and upper lip, fine visible short facial hairs.'),
    'beard_only':('beard-only','A beard on both cheeks, chin and jaw. Clean-shaven upper lip, no moustache.'),
}
PRESERVE=' Realistic individual facial hairs. Preserve the same person, lips, nose, jaw shape, lighting and photographic style.'
HAIR_DESCRIPTIONS=dict(short='Short naturally cut hair, realistic individual strands.',
    long='Long natural hair extending down beside the face toward the shoulders.',
    straight='Natural straight hair, preserve the current approximate hair length.',
    curly='Natural curly hair, detailed realistic curls, preserve the current approximate hair length.',
    wavy='Natural softly wavy hair, preserve the current approximate hair length.')


def plan_for(decision):
    value=validate(decision)
    if value['status']!='edit':return dict(executable=False,decision=value,job=None)
    action=value['action'];level=LEVELS.index(action['intensity']);tool=action['tool'];region=action['region']
    if tool=='warp':
        instruction={k:v for k,v in action.items() if k!='tool'}
        from src.llm_edit.interpreter import validate_decision
        old=validate_decision(dict(status='edit',instruction=instruction,reason=None))
        return dict(executable=True,tool=tool,decision=value,warping_decision=old,
            mask=None,job=None,execution_surface='existing-warping-application')
    mask=dict(region=region)
    if region=='iris':mask.update(side=action['selection'])
    elif region=='beard':mask.update(beard_mode='detect',beard_part='all')
    if tool=='color':
        options=dict(amount=(.35,.60,.85)[level],preserve_luminance=region=='iris')
        if action['operation']=='recolor':options['color']=COLORS[action['color']]
        else:options.update(amount=0.,brightness=(4.,8.,12.)[level]*(1 if action['direction']=='increase' else -1),
            preserve_luminance=True)
        job=dict(action='color',region=region,parameters=options)
    elif region=='hair':
        mask.update(hairstyle=action['style'])
        shade=' Preserve the existing hair color.' if action['color']=='current' else ' '+action['color'].replace('_',' ')+' hair.'
        job=dict(action='inpaint',region='hair',operation='hairstyle',
            prompt=HAIR_DESCRIPTIONS[action['style']]+shade+' Preserve the same face, ears, eyes, forehead, skin texture and lighting.',
            negative_prompt='different person, distorted face, waxy skin, artifacts, hat, jewelry',
            parameters=dict(seed=42,steps=25,max_side=1024,guidance=7.5,strength=(.80,.90,.99)[level]))
    else:
        part,description=BEARDS[action['style']]
        adding=action['operation']=='add'
        mask.update(beard_mode='create' if adding else 'detect',beard_part=part)
        if adding and action['style']=='goatee':mask['beard_style']='goatee'
        operation=('add_moustache' if action['style']=='moustache' else 'add_beard') if adding else 'remove_beard'
        density=(' Natural hair density.',' Moderately dense facial hair.',' Very dense facial hair.')[level]
        shade=(' '+action['color'].replace('_',' ')+' facial hair.') if action['color']!='current' else ''
        prompt=description+shade+density+PRESERVE if adding else (
            'Clean-shaven upper lip, remove the moustache. Preserve other beard hair.' if part=='moustache' else
            'Clean-shaven cheeks, chin and jaw. Preserve the existing moustache.' if part=='beard-only' else
            'A clean-shaven face with natural skin texture, no beard or moustache.')+(
                '' if adding else ' Preserve the same person, lips, nose, jaw shape, lighting and photographic style.')
        job=dict(action='inpaint',region='beard',operation=operation,prompt=prompt,
            negative_prompt='different person, distorted face, waxy skin, artifacts, jewelry',
            parameters=dict(seed=42,steps=25,max_side=1024,guidance=7.5,strength=.99))
    return dict(executable=True,tool=tool,decision=value,mask=mask,job=job,
        requires_mask=True,requires_visual_review=True,execution_surface='appearance')

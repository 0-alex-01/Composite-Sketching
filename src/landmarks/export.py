"""Save raw detections, annotated images and compatible neutral edit recipes."""
import importlib
import json
from PIL import Image, ImageDraw, ImageOps
from src.warping.common.editor import fingerprint
from src.warping.common.preview import overlay as region_overlay
from src.warping.eyes.preview import overlay as eye_overlay
from .mapping import MAPPING_VERSION, UNSUPPORTED


def write_json(path, value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def raw_overlay(image, pixel_xy):
    picture=image.copy(); draw=ImageDraw.Draw(picture)
    radius=max(1,round(min(image.size)/600))
    for x,y in pixel_xy:
        draw.ellipse((x-radius,y-radius,x+radius,y+radius),fill='cyan')
    return picture


def feature_overlay(image, feature, regions):
    if feature=='eyes':
        return eye_overlay(image,regions)
    spec=importlib.import_module(f'src.warping.{feature}.model').SPEC
    return region_overlay(image,regions,spec)


def mapped_overview(image, annotations):
    from src.warping.common.preview import region_box
    from src.warping.eyes.preview import eye_box
    sheet=Image.new('RGB',(960,680),'white'); draw=ImageDraw.Draw(sheet)
    for index,feature in enumerate(('eyes','eyebrows','nose','lips')):
        x,y=(index%2)*480,(index//2)*340
        draw.text((x+10,y+8),feature+(' (mesh estimate)' if feature=='nose' else ''),fill='black')
        if feature not in annotations:
            draw.text((x+10,y+45),'No valid editor geometry. See report.json.',fill='red')
            continue
        regions=annotations[feature]
        box=eye_box(regions,image.size) if feature=='eyes' else region_box(regions,image.size)
        crop=feature_overlay(image,feature,regions).crop(box)
        crop=ImageOps.contain(crop,(460,300))
        sheet.paste(crop,(x+(480-crop.width)//2,y+32+(300-crop.height)//2))
    return sheet


def save_detection(folder, image_path, image, detection, annotations, failures):
    folder.mkdir(parents=True,exist_ok=False)
    image.save(folder/'original.png')
    raw_overlay(image,detection['pixel_xy']).save(folder/'landmarks.png')
    mapped_overview(image,annotations).save(folder/'mapped_features.png')
    digest=fingerprint(image)
    raw=dict(detection,schema_version=1,image=str(image_path.resolve()),image_sha256=digest,
             coordinate_convention='EXIF-corrected RGB; x=normalized_x*width, y=normalized_y*height; no clipping')
    write_json(folder/'landmarks.json',raw)
    recipes={}
    for feature,regions in annotations.items():
        target=folder/feature; target.mkdir()
        if feature=='eyes':
            from src.warping.eyes.parameters import EyeParameters
            parameters=EyeParameters
        else:
            parameters=importlib.import_module(f'src.warping.{feature}.model').SPEC.parameter_type
        recipe=dict(schema_version=1,feature=feature,image=str(image_path.resolve()),
                    image_size=list(image.size),image_sha256=digest,
                    edits={name:parameters().to_dict() for name in regions},
                    landmark_source=dict(provider='mediapipe',mapping_version=MAPPING_VERSION,
                                         model_sha256=detection['model']['sha256'],face_index=detection['face_index'],
                                         raw_landmarks='../landmarks.json',requires_visual_review=True))
        recipe['eyes' if feature=='eyes' else 'regions']=regions
        write_json(target/'edit.json',recipe)
        feature_overlay(image,feature,regions).save(target/'landmarks.png')
        recipes[feature]=target/'edit.json'
    report=dict(schema_version=1,provider='mediapipe',mediapipe_version=detection['mediapipe_version'],
                mapping_version=MAPPING_VERSION,model=detection['model'],
                image_size=list(image.size),face_index=detection['face_index'],detected_faces=detection['detected_faces'],
                recipes={key:str(path.resolve()) for key,path in recipes.items()},
                valid_regions={key:list(regions) for key,regions in annotations.items()},
                rejected=failures,unsupported=UNSUPPORTED,
                note='Geometrisch geprüft, keine Sichtbarkeitsgarantie. Nase enthält explizite Mesh-Näherungen.')
    write_json(folder/'report.json',report)
    return recipes

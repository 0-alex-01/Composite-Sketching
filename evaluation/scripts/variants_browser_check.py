"""UI/transaction check with an explicit seed-aware test double, not SDXL."""
import json
from pathlib import Path
import sys
import threading
from copy import deepcopy
from io import BytesIO

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.cache/browser-check'))
import numpy as np
from PIL import Image
from src.integrated_prototype.session import ExistingTools,IntegratedSession
from src.integrated_prototype.browser import BrowserWorkbench,create_server


def main():
    from playwright.sync_api import sync_playwright
    output=ROOT/'.cache/final-validation/variants-browser';output.mkdir(parents=True,exist_ok=True)
    calls=[]
    class Tools(ExistingTools):
        def mask(self,image,plan):
            mask=Image.new('L',image.size);mask.paste(255,(30,30,110,110));return mask
        def inpaint(self,image,mask,plan,folder,progress):
            calls.append(dict(base=np.asarray(image).copy(),mask=np.asarray(mask).copy(),plan=deepcopy(plan)))
            pixels=np.asarray(image).copy();rng=np.random.default_rng(plan['job']['parameters']['seed'])
            pixels[np.asarray(mask)>0]=rng.integers(30,220,(int((np.asarray(mask)>0).sum()),3),dtype='uint8')
            return Image.fromarray(pixels),dict(model='explicit_UI_test_double',message='UI-Testvariante')
    session=IntegratedSession(output,tools=Tools());workbench=BrowserWorkbench(session=session)
    server=create_server(workbench,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    report=dict(kind='UI_contract_test_double_no_diffusion',checks=[])
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(executable_path='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',headless=True,args=['--disable-gpu'])
            page=browser.new_page(viewport=dict(width=1440,height=1000));errors=[];page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(f'http://127.0.0.1:{server.server_port}');page.wait_for_function('state && catalog')
            def wait():
                page.wait_for_function('!active && state && !state.busy',timeout=120000)
                state=page.evaluate('state')
                if state['error']:raise RuntimeError(state['error'])
                return state
            page.locator('#upload').set_input_files(str(ROOT.parent/'data/05000/05026.png'))
            page.wait_for_function('state && state.loaded && !state.busy && !active',timeout=120000);wait()
            base=np.asarray(session.current).copy()
            page.locator('#direct').evaluate('(e)=>e.open=true');page.select_option('#tool','inpaint');page.locator('#direct-apply').click();wait()
            page.locator('#reviewed').check();page.locator('#apply').click();state=wait()
            assert len(state['variants']['candidates'])==3 and session.cursor==0
            page.screenshot(path=str(output/'three.png'),full_page=True)
            page.locator('#discard-variants').click();wait();assert session.cursor==0
            np.testing.assert_array_equal(session.current,base)
            report['checks'].append('3 Kandidaten erzeugt, alle verworfen, Ausgangsbild pixelidentisch')
            page.locator('#direct-apply').click();wait();page.select_option('#variant-count','5');page.locator('#reviewed').check();page.locator('#apply').click();state=wait()
            assert len(state['variants']['candidates'])==5 and session.cursor==0
            page.screenshot(path=str(output/'five.png'),full_page=True)
            page.locator('#variant-results button').nth(2).click();wait();assert session.cursor==1
            chosen=np.asarray(session.current).copy()
            page.locator('#undo').click();wait();np.testing.assert_array_equal(session.current,base)
            page.locator('#redo').click();wait();np.testing.assert_array_equal(session.current,chosen)
            report['checks'].append('5 Kandidaten, genau eine Übernahme, ein Undo-Schritt, Redo pixelidentisch')
            assert len(calls)==8
            expected=deepcopy(calls[0]['plan']);expected['job']['parameters'].pop('seed')
            for call in calls:
                np.testing.assert_array_equal(call['base'],base)
                plan=deepcopy(call['plan']);plan['job']['parameters'].pop('seed');assert plan==expected
                np.testing.assert_array_equal(call['mask'],calls[0]['mask'])
            report['checks'].append('Alle Seeds erhalten denselben bestätigten Eingang, dieselbe Maske und denselben Prompt')
            page.fill('#prompt','Die Nase etwas breiter');page.locator('#send').click();wait();assert session.cursor==2
            report['checks'].append('Geometrische Änderung nach übernommener Testvariante')
            report['javascript_errors']=errors;report['seed_count']=len(calls)
            browser.close()
    finally:
        server.shutdown();server.server_close();workbench.close();thread.join()
    (output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

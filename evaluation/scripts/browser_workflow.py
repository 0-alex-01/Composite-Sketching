"""Real Edge UI run. Playwright is optional and never installed automatically."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8766')
    parser.add_argument('--image',type=Path,default=ROOT.parent/'data/05000/05026.png')
    parser.add_argument('--output',type=Path,default=ROOT/'.cache/final-validation/browser')
    parser.add_argument('--browser',default='C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
    args=parser.parse_args()
    # Reuse an existing optional Playwright installation in this workspace.
    cached=ROOT/'.cache/browser-check'
    if cached.exists():sys.path.insert(0,str(cached))
    from playwright.sync_api import sync_playwright
    args.output.mkdir(parents=True,exist_ok=True)
    report=dict(kind='real_browser_real_FFHQ_real_MediaPipe',checks=[],javascript_errors=[])
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=args.browser,headless=True,args=['--disable-gpu'])
        page=browser.new_page(viewport=dict(width=1440,height=1000))
        page.on('pageerror',lambda error:report['javascript_errors'].append(str(error)))
        page.goto(args.url)
        page.wait_for_function('state && catalog')
        def wait():
            page.wait_for_function('!active && state && !state.busy',timeout=180000)
            state=page.evaluate('state')
            if state['error']:raise RuntimeError(state['error'])
            return state
        def save(name):page.screenshot(path=str(args.output/(name+'.png')),full_page=True)
        page.locator('#browse-start').click();state=wait()
        assert len(state['retrieval']['results'])==5
        page.locator('#start-results button').first.click();state=wait()
        assert state['loaded'] and state['cursor']==0
        report['checks'].append('Fünf echte Galeriebilder, Auswahl lädt vollständiges Original')
        save('01-start')
        for i,text in enumerate(['Die Nase etwas breiter','Die Lippen etwas voller','Der Kiefer etwas markanter']):
            page.fill('#prompt',text);page.locator('#send').click();state=wait()
            assert state['cursor']==i+1,(text,state)
            report['checks'].append(text)
        save('02-three-edits')
        page.locator('#undo').click();assert wait()['cursor']==2
        page.locator('#redo').click();assert wait()['cursor']==3
        page.locator('#difference-toggle').click();save('03-difference')
        page.locator('#difference-toggle').click()
        with page.expect_download() as downloaded:page.locator('#download').click()
        downloaded.value.save_as(str(args.output/'browser-export.png'))
        page.locator('.developer details').evaluate('(e)=>e.open=true')
        with page.expect_download() as downloaded:page.locator('a[href="/export.zip"]').click()
        downloaded.value.save_as(str(args.output/'browser-session.zip'))
        report['checks'].extend(['Undo/Redo','Differenzansicht','PNG-Download','Sitzungs-ZIP mit Zwischenständen'])
        revision=state['revision']
        page.locator('#upload').set_input_files(str(args.image.resolve()))
        page.wait_for_function('state && state.revision>'+str(revision)+' && !state.busy && !active',timeout=120000);wait()
        page.fill('#prompt','Mach die gesamte Nase ein kleines bisschen kürzer');page.locator('#send').click();state=wait()
        assert state['cursor']==1
        report['checks'].append('05026.png: Nasenkürzung über deutschen Dialog')
        for text in ['Die Nase etwas breiter','Die Lippen etwas voller']:
            page.fill('#prompt',text);page.locator('#send').click();state=wait()
        assert state['cursor']==3
        report['checks'].append('05026.png: Nasenkürzung → Nasenbreite → Lippen auf demselben aktuellen Bildstand')
        for text,cursor in [('Mach das wieder rückgängig',2),('Wiederholen',3)]:
            page.fill('#prompt',text);page.locator('#send').click();state=wait();assert state['cursor']==cursor
        report['checks'].append('Undo/Redo über deutsche Texteingabe')
        save('04-05026-shortening')
        with page.expect_download() as downloaded:page.locator('a[href="/export.zip"]').click()
        downloaded.value.save_as(str(args.output/'05026-session.zip'))
        page.set_viewport_size(dict(width=390,height=844))
        page.wait_for_timeout(300)
        report['mobile_horizontal_overflow']=page.evaluate('document.documentElement.scrollWidth>innerWidth')
        save('05-mobile')
        report['final_state']=state
        browser.close()
    (args.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='final_state'},ensure_ascii=False,indent=2))


if __name__=='__main__':main()

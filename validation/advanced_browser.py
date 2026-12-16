from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
from futureonaut_xai import export_academy,export_advanced_academy,run_lab
with TemporaryDirectory() as d:
    p=Path(d);export_advanced_academy(p/'advanced.html');export_academy(p/'academy.html');run_lab('probability',prior=.5).export(p/'test.json')
    with sync_playwright() as pw:
        browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox']);page=browser.new_page(viewport={'width':1360,'height':1000});errors=[];page.on('pageerror',lambda e:errors.append(str(e)));page.set_content((p/'advanced.html').read_text());page.locator('#lab').wait_for();values=page.locator('#lab option').evaluate_all('(xs)=>xs.map(x=>x.value)');assert len(values)==21
        for v in values:
            page.select_option('#lab',v);page.click('#last');assert 'Recorded Python' in page.locator('#origin').inner_text();assert page.locator('#state').inner_text();print(v,'replay OK')
        page.select_option('#lab','probability');page.locator('#controls label').filter(has_text='prior').locator('select').select_option('0.5');page.click('#live');assert 'Live browser' in page.locator('#origin').inner_text();assert '0.94737' in page.locator('#metrics').inner_text();page.locator('#import').set_input_files(p/'test.json');page.wait_for_function("document.getElementById('origin').textContent.includes('Imported')");page.select_option('#lab','optimizers');page.click('#live');page.click('#last');assert '200 / 200' in page.locator('#position').inner_text();page.screenshot(path='/mnt/data/Futureonaut_v06_advanced_preview.png',full_page=True);page.set_content((p/'academy.html').read_text());assert page.locator('#nav button').count()==15;page.locator('#advanced-panel summary').click();page.frame_locator('#advanced-frame').locator('#lab').wait_for();assert page.frame_locator('#advanced-frame').locator('#lab option').count()==21;assert not errors,errors;browser.close();print('21 recorded labs, live Bayes and optimizers, import, embedded catalogue: PASS; zero page errors')

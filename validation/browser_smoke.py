from playwright.sync_api import sync_playwright
from pathlib import Path
p=Path('demos/Dynamic_Model_Builder.html').resolve()
with sync_playwright() as pw:
 b=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox']);page=b.new_page(viewport={'width':1360,'height':1000},accept_downloads=True);errors=[];workers=[];page.on('pageerror',lambda e:errors.append(str(e)));page.on('worker',lambda w:workers.append(w.url));page.set_content(p.read_text());print('initial',page.locator('#metrics').inner_text(),flush=True)
 page.locator('#one').click();page.wait_for_function("document.querySelector('#metrics').textContent.includes('Epoch 1 ·')");page.locator('#budget').click();page.wait_for_function("document.querySelector('#metrics').textContent.includes('Epoch 1000 ·')",timeout=60000);print('trained',page.locator('#metrics').inner_text(),flush=True)
 page.locator('#save').click();page.locator('#depth').select_option('0');page.locator('#build').click();page.locator('#budget').click();page.wait_for_function("document.querySelector('#metrics').textContent.includes('Epoch 1000 ·')",timeout=60000);page.locator('#save').click();print('objective',page.locator('#objective').inner_text(),flush=True);assert 'passed' in page.locator('#objective').inner_text()
 page.locator('#depth').select_option('3');page.locator('#width0').select_option('3');page.locator('#width1').select_option('6');page.locator('#width2').select_option('2');page.locator('#activation1').select_option('relu');page.locator('#build').click();page.locator('#pair').click();print('pair',page.locator('#pairResult').inner_text(),flush=True);page.locator('#epochs').fill('10000');page.locator('#budget').click();page.locator('#pause').click();print('paused',page.locator('#status').inner_text(),flush=True);page.locator('#sample').select_option('custom');
 for _ in range(4):page.locator('#next').click()
 print('prediction',page.locator('#result').inner_text(),flush=True)
 with page.expect_download() as dl:page.locator('#export').click()
 print('download',dl.value.suggested_filename,flush=True);print('worker events',len(workers),'errors',errors,flush=True);assert workers and not errors;page.screenshot(path='validation/browser_preview.png',full_page=True);b.close()

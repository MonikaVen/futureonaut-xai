from pathlib import Path
import json
import numpy as np
from playwright.sync_api import sync_playwright
from futureonaut_xai.sequence import tcn

with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1400,'height':1000},accept_downloads=True)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(Path('demos/Futureonaut_Academy.html').read_text())
    page.locator('#nav button').nth(8).click()
    page.locator('#controls select').nth(0).select_option('1') # TCN
    page.locator('#controls select').nth(1).select_option('3') # length 24
    page.locator('#run').click();page.wait_for_function("document.getElementById('status').textContent.startsWith('Computed')");page.locator('#last').click()
    state=json.loads(page.locator('#state').text_content());assert 'rnn_output' in state
    expected,trace=tcn(state['input']);np.testing.assert_allclose(state['output'],expected,rtol=0,atol=1e-14)
    assert '8' in page.locator('#metrics').inner_text()
    page.locator('label').filter(has_text='Convolutions per TCN block').locator('select').select_option(label='2') # 2 conv/block
    page.wait_for_function("document.getElementById('status').textContent.includes('Configuration changed')")
    page.locator('#run').click();page.wait_for_function("document.getElementById('status').textContent.startsWith('Computed')");page.locator('#last').click()
    state=json.loads(page.locator('#state').text_content());expected,trace=tcn(state['input'],convolutions_per_block=2)
    np.testing.assert_allclose(state['output'],expected,rtol=0,atol=1e-14)
    assert '15' in page.locator('#metrics').inner_text()
    page.locator('#save').click()
    with page.expect_download() as dl:page.locator('#export-all').click()
    assert dl.value.suggested_filename=='futureonaut-curriculum-evidence.json'
    assert not errors,errors
    print('TCN controls, Python–browser agreement, RF=8/15, evidence export: PASS; browser errors: 0')
    browser.close()

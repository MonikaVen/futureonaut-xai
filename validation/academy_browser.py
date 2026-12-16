from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser=pw.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox'])
    page=browser.new_page(viewport={'width':1400,'height':1000},accept_downloads=True)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.set_content(Path('demos/Futureonaut_Academy.html').read_text())
    for i in range(15):
        page.locator('#nav button').nth(i).click()
        assert f'Week {i+1:02d}' in page.locator('#title').inner_text()
        if i==6:
            frame=page.frame_locator('#builder-frame');frame.locator('#one').click()
            frame.locator('#metrics').wait_for();page.wait_for_timeout(500)
            assert 'Epoch 1' in frame.locator('#metrics').inner_text(),frame.locator('#metrics').inner_text()
        else:
            page.locator('#run').click();page.locator('#last').click();assert page.locator('#state').text_content().strip().startswith('{');assert 'Computed' in page.locator('#status').inner_text()
            page.locator('#save').click()
        print(f'Week {i+1:02d}: browser passed')
    with page.expect_download() as dl:page.locator('#export-all').click()
    assert dl.value.suggested_filename=='futureonaut-curriculum-evidence.json'
    page.locator('#nav button').nth(9).click();page.locator('#last').click();page.locator('#chart').scroll_into_view_if_needed();page.screenshot(path='validation/academy_preview.png')
    print('Browser errors:',errors);assert not errors
    browser.close()

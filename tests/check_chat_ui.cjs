/** Run with Node and Playwright (Chromium). No model or GPU required. */
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const path = require('node:path');
const ui = path.join(__dirname, '../crates/spud/src/resident/serve');

async function check(browser) {
  const page = await browser.newPage();
  page.setDefaultTimeout(4000);
  const errors = [], requests = [];
  let capacity = 262144, vision = false;
  page.on('pageerror', err => { errors.push(err); console.error(err); });
  const answer = '## Greeting\n**Hello** 香港\n\n```js\nlet x = 42;\n```\n<img src=x onerror=alert(1)>';
  let finishSlow;
  const slow = new Promise(resolve => { finishSlow = resolve; });
  await page.route('http://spud.test/**', async route => {
    const url = new URL(route.request().url());
    if (url.pathname === '/health') return route.fulfill({json:{
      active:1, queued:1, active_stage:'first_token', progress_age_ms:21000
    }});
    if (url.pathname === '/v1/models') return route.fulfill({json:{max_request_bytes:1048576,data:[{id:'spud',vision,video_frames:vision,context_length:capacity}]}});
    if (url.pathname === '/v1/chat/completions') {
      const body = route.request().postDataJSON();
      requests.push(body);
      if (body.messages.at(-1).content === 'slow') {
        await slow;
      }
      if (body.messages.at(-1).content === 'fail') {
        return route.fulfill({status:400,json:{error:{message:'test error'}}});
      }
      const events = [{choices:[{delta:{reasoning_content:'Thinking text'}}]},
        {choices:[{delta:{content:answer}}]}, {choices:[],usage:{total_tokens:456},timings:{prefill_tps:123,decode_tps:45,speculation:'mtp-2'}}];
      return route.fulfill({contentType:'text/event-stream',body:events.map(e =>
        'data: ' + JSON.stringify(e) + '\n\n').join('') + 'data: [DONE]\n\n'});
    }
    const file = url.pathname === '/' ? 'chat.html' : url.pathname.slice(1);
    if (!['chat.html','chat.js','chat.css'].includes(file)) return route.abort();
    return route.fulfill({path:path.join(ui,file)});
  });
  const click = selector => page.click(selector);
  const ask = async text => {
    await page.fill('#message',text);
    await click('#send');
    await page.waitForSelector('#reset:enabled',{state:'attached'});
  };
  await page.goto('http://spud.test/');
  await page.waitForSelector('#message:enabled');
  assert.equal(await page.isVisible('#attach'),false);
  assert.equal(await page.getAttribute('html','data-theme'),'dark');
  assert.equal(await page.evaluate(() => getComputedStyle(document.body).backgroundColor),'rgb(13, 17, 23)');
  assert.equal(await page.evaluate(() => getComputedStyle(document.body).display),'flex');
  assert.equal(await page.isVisible('#menu'),false);
  assert.equal(await page.textContent('#output'),'Output · 32K');
  await click('#settings');
  assert.equal(await page.inputValue('#preset'),'32768');
  assert.equal(await page.inputValue('[name=temperature]'),'0.7');
  assert.equal(await page.inputValue('[name=top_p]'),'0.9');
  assert.equal(await page.inputValue('[name=top_k]'),'20');
  assert.equal(await page.inputValue('[name=reasoning_effort]'),'high');
  await page.selectOption('#preset','custom');
  await page.selectOption('[name=theme]','dark');
  await page.selectOption('[name=reasoning_effort]','low');
  await page.fill('[name=temperature]','0.7');
  await page.fill('[name=system]','Speak briefly');
  await page.fill('[name=max_tokens]','64');
  await click('#controls .primary');
  await ask('First');
  assert.equal(requests[0].temperature,0.7);
  assert.equal(requests[0].mtp_sampling,undefined);
  assert.equal(requests[0].stream_options.live_timings,true);
  assert.equal(requests[0].max_tokens,64);
  assert.equal(requests[0].reasoning_effort,'low');
  assert.equal(requests[0].messages[0].role,'system');
  assert.equal(await page.textContent('pre code'),'let x = 42;');
  assert.equal(await page.locator('#log img').count(),0);
  assert.equal(await page.textContent('.markdown strong'),'Hello');
  await click('.code button');
  assert.equal(await page.textContent('.code button'),'Copied');
  assert.match(await page.textContent('#context span'),/456 \/ 262,144/);
  await click('#output');
  await page.selectOption('#preset','auto');
  await click('#fast');
  assert.equal(await page.locator('[name=mtp_sampling]').count(),0);
  await click('#controls .primary');
  await click('#retry');
  await page.waitForSelector('#retry:visible');
  assert.equal(requests[1].messages.length,2);
  assert.equal(requests[1].fit_context,true);
  assert.equal(requests[1].max_tokens,undefined);
  assert.equal(requests[1].temperature,0);
  assert.equal(requests[1].mtp_sampling,undefined);
  await ask('Follow up');
  assert.equal(requests[2].messages[2].content,answer);
  assert.equal(requests[2].messages[2].reasoning_content,'Thinking text');
  await click('#actions');
  await page.fill('#rename input','Renamed');
  await click('#rename .primary');
  await click('#reset');
  assert.match(await page.textContent('#context span'),/0 \/ 262,144/);
  await click('#output');
  await click('#defaults');
  await page.selectOption('[name=theme]','dark');
  await click('#controls .primary');
  await ask('Second');
  assert.equal(requests[3].max_tokens,32768);
  assert.equal(requests[3].temperature,0.7);
  assert.equal(requests[3].reasoning_effort,'high');
  assert.equal(requests[3].fit_context,true);
  assert.equal(requests[3].messages.length,1);
  await page.fill('#search','follow up');
  await click('nav button');
  assert.equal(await page.textContent('#title'),'Renamed');
  await page.reload();
  await page.waitForSelector('#retry');
  assert.equal(await page.textContent('#title'),'Renamed');
  assert.equal(await page.locator('footer').count(),2);
  assert.match(await page.locator('footer').first().textContent(),/123.00 tok\/s/);
  assert.equal(await page.getAttribute('html','data-theme'),'dark');
  await ask('fail');
  assert.equal(await page.textContent('#notice'),'test error');
  assert.equal(await page.locator('footer').count(),2);
  await page.setViewportSize({width:375,height:740});
  await click('#actions');
  const download = page.waitForEvent('download');
  await click('#export');
  assert.equal((await download).suggestedFilename(),'Renamed.md');
  await click('#actions');
  page.once('dialog', dialog => dialog.accept());
  await click('#delete');
  await click('#menu');
  assert.equal(await page.locator('nav button').count(),1);
  await click('nav button');
  assert.equal(await page.textContent('#title'),'Second');
  assert.ok(await page.evaluate(() => document.body.scrollWidth <= document.documentElement.clientWidth));
  await click('#new');
  const html = '<!DOCTYPE html><html><head><title>Black Hole Demonstration</title></head>' + 'x'.repeat(5000);
  await ask(html);
  assert.equal(await page.textContent('#title'),'Black Hole Demonstration');
  assert.equal(await page.isVisible('.user details div'),false);
  await click('.user summary');
  assert.equal(await page.textContent('.user details div'),html);
  assert.match(await page.textContent('footer'),/MTP-2/);
  for (capacity of [524288, 1048576]) {
    await page.reload();
    await page.waitForSelector('#message:enabled');
    assert.equal(await page.getAttribute('[name=max_tokens]', 'max'), String(capacity));
    assert.ok((await page.textContent('#context span')).includes(capacity.toLocaleString('en-US')));
  }
  await page.fill('#message','slow');
  await click('#send');
  await page.getByText('Server · Generating first token · 1 queued · No progress for 21 s').waitFor({timeout:9500});
  finishSlow();
  await page.waitForSelector('#reset:enabled',{state:'attached'});
  assert.ok(!(await page.innerText('#log')).includes('No progress'));
  assert.deepEqual(errors,[]);
  vision = true;
  await page.reload();
  await page.waitForSelector('#message:enabled');
  await click('#new');
  const png = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', 'base64');
  await page.setInputFiles('#files', Array.from({length:65}, (_,i) =>
    ({name:i+'.png', mimeType:'image/png', buffer:png})));
  await page.waitForFunction(() => document.querySelectorAll('#attachments img').length === 65);
  await ask('Count images');
  assert.equal(requests.at(-1).messages.at(-1).content.filter(p => p.type === 'image_url').length,65);
  await page.setInputFiles('#files', {name:'large.png', mimeType:'image/png', buffer:Buffer.alloc(800000)});
  await page.getByText(/Images exceed the request limit of 1 MiB/).waitFor();
  assert.deepEqual(errors,[]);
  // Two seconds of red then blue, 2 fps VP9, generated from four solid frames.
  const clip = Buffer.from(
    'GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQJChYECGFOAZwEAAAAAAAJUEU2bdLpNu4tTq4QVSalmU6yBoU27i1Or' +
    'hBZUrmtTrIHWTbuMU6uEElTDZ1OsggEnTbuMU6uEHFO7a1OsggI+7AEAAAAAAABZAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA' +
    'AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVSalmsCrX' +
    'sYMPQkBNgIxMYXZmNjEuMS4xMDBXQYxMYXZmNjEuMS4xMDBEiYhAn0AAAAAAABZUrmvMrgEAAAAAAABD14EBc8WI9xAf5JlL' +
    'TbicgQAitZyDdW5kiIEAhoVWX1ZQOYOBASPjg4QdzWUA4JSwgai6gXCagQJVsIhVt4ECVbiBAhJUw2f+c3OfY8CAZ8iZRaOH' +
    'RU5DT0RFUkSHjExhdmY2MS4xLjEwMHNz2WPAi2PFiPcQH+SZS024Z8ikRaOHRU5DT0RFUkSHl0xhdmM2MS4zLjEwMCBsaWJ2' +
    'cHgtdnA5Z8ihRaOIRFVSQVRJT05Eh5MwMDowMDowMi4wMDAwMDAwMDAAH0O2dUCO54EAo7KBAACAgkmDQgAKcAb2ADgkHBhK' +
    'AAAwYAAAE7//+HMQAAj////3FNv////+rHWQ5o7AAKOVgQH0AIYAQJKcAFAAAAMgAABaLNgAo6eBA+gAhgBAkpwATuAAA2AA' +
    'AAEz//8dZgAEf///+yoj///zUFdCiACjlYEF3ACGAECSnABQAAADIAAAWizYABxTu2uRu4+zgQC3iveBAfGCAarwgQM=', 'base64');
  await click('#new');
  await page.setInputFiles('#files', {name:'pair.webm', mimeType:'video/webm', buffer:clip});
  await page.waitForSelector('#attachments img');
  await ask('Watch the colors');
  const video = requests.at(-1).messages.at(-1).content[0];
  assert.equal(video.type, 'video_frames');
  assert.equal(video.fps, 2);
  assert.equal(video.frames.length, 4);
  assert.ok(video.frames.every(frame => frame.startsWith('data:image/jpeg;base64,')));
  assert.notEqual(video.frames[0],video.frames[3]);
  assert.deepEqual(errors,[]);
  console.log('Chat UI passed');
}
// Optional live run with a local vision server and an image containing "OPEN 42".
async function vision(browser, url, image) {
  const page = await browser.newPage();
  page.setDefaultTimeout(60000);
  const errors = [];
  page.on('pageerror', e => errors.push(e.message));
  await page.goto(url);
  await page.waitForSelector('#attach:visible');
  await page.setInputFiles('#files', image);
  await page.click('#attachments button');
  assert.equal(await page.isVisible('#attachments'),false);
  await page.setInputFiles('#files', image);
  await page.waitForSelector('#attachments img');
  const finish = async selector => {
    await page.click(selector);
    await page.waitForSelector('#retry:visible');
    assert.equal(await page.textContent('#notice'),'');
  };
  await page.fill('#message','Transcribe the text in this image. Output only its text.');
  await finish('#send');
  assert.match(await page.textContent('.markdown'),/OPEN\s+42/i);
  assert.match(await page.textContent('footer'),/MTP-2/);
  assert.match(await page.textContent('footer'),/Vision (GPU|CPU)/);
  await finish('#retry');
  assert.match(await page.textContent('footer'),/Image cached/);
  assert.equal(await page.locator('.user img').count(),1);
  await page.reload();
  await page.waitForSelector('.user img');
  assert.ok(await page.locator('.user img').evaluate(img => img.naturalWidth > 0));
  await page.fill('#message','What number did you see in the image? Just digits.');
  await finish('#send');
  assert.match(await page.locator('.markdown').last().textContent(),/42/);
  assert.deepEqual(errors,[]);
  console.log('Live vision browser checks passed');
}
(async () => {
  const browser = await chromium.launch();
  try {
    await check(browser);
    if (process.argv[2]) await vision(browser, process.argv[2], process.argv[3]);
  } finally { await browser.close(); }
})();

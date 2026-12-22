'use strict';
const fs = require('node:fs');
const path = require('node:path');
const {createServer} = require('node:http');
const {once} = require('node:events');
const {createHash} = require('node:crypto');
const {chromium} = require('playwright');

function loadPolicy(prefix) {
  const bytes = fs.readFileSync(prefix + '.bin');
  const manifest = fs.readFileSync(prefix + '.json');
  const meta = JSON.parse(manifest);
  const hash = createHash('sha256').update(bytes).digest('hex');
  if (meta.format !== 'chokepoint.browser-policy.v1' || meta.bytes !== bytes.length || meta.sha256 !== hash)
    throw Error('The exported weights do not match the policy manifest');
  return {bytes, manifest, hash};
}

// Serve only the official static build on a random loopback port. No recordings,
// imported maps or model candidates are placed in the game directory.
const types = {'.js':'text/javascript', '.json':'application/json', '.css':'text/css',
  '.html':'text/html', '.svg':'image/svg+xml', '.cpmap':'application/json',
  '.webp':'image/webp', '.png':'image/png', '.jpg':'image/jpeg',
  '.ogg':'audio/ogg', '.mp3':'audio/mpeg', '.wav':'audio/wav', '.woff2':'font/woff2'};

async function withGame(game, run) {
  const root = fs.realpathSync(game);
  const dist = path.basename(root) === 'dist' ? root : path.join(root,'dist');
  if (!fs.existsSync(path.join(dist,'engine/start.js')))
    throw Error('Missing official build. Run npm run build in the game repo and pass --game PATH.');
  const server = createServer(async (req,res) => {
    try {
      if (!['GET','HEAD'].includes(req.method)) return res.writeHead(405).end();
      const name = decodeURIComponent(new URL(req.url,'http://127.0.0.1').pathname);
      const target = await fs.promises.realpath(path.join(dist, name === '/' ? 'index.html' : name));
      if (!target.startsWith(dist + path.sep)) throw Error();
      const data = await fs.promises.stat(target);
      if (!data.isFile()) throw Error();
      res.writeHead(200,{'Content-Type':types[path.extname(target)] || 'application/octet-stream',
        'Content-Length':data.size,'Cache-Control':'no-store'});
      if (req.method === 'HEAD') return res.end();
      const stream = fs.createReadStream(target);
      stream.on('error', () => res.destroy());
      res.on('close', () => stream.destroy());
      stream.pipe(res);
    } catch { res.writeHead(404).end(); }
  });
  let browser;
  try {
    server.listen(0,'127.0.0.1');
    await once(server,'listening');
    const base = 'http://127.0.0.1:' + server.address().port;
    browser = await chromium.launch({channel:process.env.CHROME_CHANNEL || 'chrome',headless:true});
    const page = await browser.newPage({locale:'en-CA',viewport:{width:960,height:540},serviceWorkers:'block'});
    page.setDefaultTimeout(90000);
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    await page.goto(base + '/#mods', {waitUntil:'domcontentloaded'});
    await page.waitForFunction(() => !!window.ChokepointMods);
    const version = browser.version();
    return await run({page, base, errors, version, dist});
  } finally {
    try { await browser?.close(); }
    finally { server.close(); server.closeAllConnections(); }
  }
}

// Pin only this isolated page to the candidate. Keep the game's normal integrity,
// schema, tensor and numerical checks in the load path.
async function usePolicy({page,dist}, prefix) {
  const policy = loadPolicy(prefix);
  const start = fs.readFileSync(path.join(dist,'engine/start.js'),'utf8');
  const pin = /window\.CPBotModelHash\s*=\s*'[a-f0-9]{64}'/;
  if (!pin.test(start)) throw Error('Unrecognized game model configuration');
  const body = start.replace(pin,"window.CPBotModelHash = '"+policy.hash+"'");
  await page.route(/\/engine\/start\.js(?:\?|$)/, r => r.fulfill({contentType:'text/javascript',body}));
  await page.route(/\/assets\/ml\/bots-v3-b\.json(?:\?|$)/, r =>
    r.fulfill({contentType:'application/json',body:policy.manifest}));
  await page.route(/\/assets\/ml\/bots-v3-b\.bin(?:\?|$)/, r =>
    r.fulfill({contentType:'application/octet-stream',body:policy.bytes}));
  return policy.hash;
}

async function checkFixture(page, filename) {
  const fixture = JSON.parse(fs.readFileSync(filename));
  return page.evaluate(async vectors => {
    const {manifest,kernel} = await CPBrowserPolicy.load();
    if (vectors.sha256 !== manifest.sha256 || !vectors.rows.length) throw Error('Reference model mismatch');
    const logits = kernel.predict(vectors.rows.map(({input}) =>
      ({values:input.slice(0,144),mask:input.slice(144)})));
    const reference = vectors.rows.flatMap(row=>row.logits);
    if (reference.length !== logits.length) throw Error('Unexpected output size');
    const error = Math.max(...reference.map((v,i)=>Math.abs(v-logits[i])));
    if (!(error <= 2e-5)) throw Error('PyTorch and browser predictions diverged by ' + error);
    return {vectors:vectors.rows.length, maxLogitError:error, backend:kernel.backend};
  }, fixture);
}

module.exports = {withGame, loadPolicy, usePolicy, checkFixture};

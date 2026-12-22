// Exercise installation, live ML, all ten recorder tracks and conversion.
// These short launch checks are intentionally excluded from training datasets.
const {parseArgs} = require('node:util');
const assert = require('node:assert/strict');
const os = require('node:os');
const path = require('node:path');
const fs = require('node:fs');
const {withGame} = require('../ml/selfplay/browser.cjs');
const {options} = require('../ml/selfplay/run.cjs');
const {listMaps,packageMissions} = require('../ml/selfplay/maps.cjs');
const {start,scenario,saveArchive} = require('../ml/selfplay/match.cjs');
const {convert} = require('../ml/dataset/convert.cjs');

async function check(session,map,folder) {
  const {page,errors}=session;
  const match=scenario(map,18);
  await start(session,map,match,{policy:'ml',bots:'tactical'},null,true);
  const {meta,d}=await page.evaluate(async()=>{
    const policy=window.__G.botPolicy;
    for (let i=0;i<30 && policy.diagnostics().batches<16;i++) window.__spectator.step(30);
    await policy.finish('exit');
    const [meta]=await CPGameplayStore.list();
    return {meta,d:policy.diagnostics()};
  });
  assert.equal(d.mode,'ml');
  assert(d.predictions>0 && meta?.complete && meta.botCount===10);
  const file=await saveArchive(page,meta,match,map,d.model,folder);
  const data=convert([path.join(folder,file)],path.join(folder,'sample'));
  assert.equal(new Set(data.segments.map(s=>s.actor)).size,10);
  assert(data.segments.every(s=>s.map===map.id && s.variant===map.variant && s.mapHash===map.hash));
  assert.deepEqual(errors,[]);
  console.log('OK',map.id,map.variant,data.rows,'rows');
}

async function main() {
  const {values,positionals}=parseArgs({options:{game:{type:'string'}},allowPositionals:true});
  const game=values.game || options(['--list']).game;
  let played=0,skipped=0;
  const failures=[];
  // A new browser for each package isolates installed IDs and large assets.
  for (const file of positionals.length ? positionals : [null]) {
    await withGame(game,async session=>{
      const maps=file ? await packageMissions(session.page,file) : await listMaps(session.page);
      if (!maps.length) {
        console.log('No team missions',path.basename(file));
        skipped++;
      }
      for (const map of maps) {
        const work=fs.mkdtempSync(path.join(os.tmpdir(),'cpml-check-'));
        try {
          await check(session,map,work);
          played++;
        } catch (e) {
          console.error(map.id,map.variant,e.message);
          failures.push(map.id+'/'+map.variant);
          session.errors.length=0;
        } finally {
          fs.rmSync(work,{recursive:true,force:true});
        }
      }
    });
  }
  console.log(played,'variants passed,',skipped,'packages without 5v5');
  if (failures.length) throw Error('Failed: '+failures.join(', '));
}
main().catch(e=>{console.error(e);process.exitCode=1;});

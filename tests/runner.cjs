'use strict';
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const os = require('node:os');
const {createHash} = require('node:crypto');
const {scenario,schedule} = require('../ml/selfplay/match.cjs');
const {options,run} = require('../ml/selfplay/run.cjs');
const {loadPolicy} = require('../ml/selfplay/browser.cjs');

const frimas={id:'frontenac',variant:'defusal',mode:'defusal'};
function scratch(t) {
  const dir=fs.mkdtempSync(path.join(os.tmpdir(),'cpml-test-'));
  t.after(()=>fs.rmSync(dir,{recursive:true,force:true}));
  return dir;
}

test('pilot seeds cover all splits and follow the same partition on later runs',()=>{
  const small=schedule(frimas,18,3);
  assert.deepEqual(new Set(small.map(m=>m.split)),new Set(['train','validation','test']));
  const large=schedule(frimas,18,100);
  const counts=large.reduce((c,m)=>{c[m.split]++; return c;},{train:0,validation:0,test:0});
  assert.deepEqual(counts,{train:80,validation:10,test:10});
  assert.equal(new Set(large.map(m=>m.matchId)).size,100);
  for (const m of small) {
    assert.deepEqual(scenario(frimas,m.seed),m);
    assert.deepEqual(large.find(x=>x.seed===m.seed),m);
  }
  assert.throws(()=>schedule(frimas,0xffffffff,3),/smaller/);
});

test('map names, controller and labels never pick the data split',()=>{
  const one={...frimas,hash:'f'.repeat(64)};
  const id=m=>scenario(m,18).matchId;
  assert.equal(id(one),id({...one,id:'mod-renamed',name:'Other',policy:'scripted'}));
  assert.notEqual(id(one),id({...one,hash:'a'.repeat(64)}));
  assert.notEqual(id(frimas),id({...frimas,variant:'vip',mode:'vip'}));
});

test('runner requires valid settings and keeps existing run directories intact',async t=>{
  const dir=scratch(t);
  const args=['--out',dir];
  assert.throws(()=>options([]),/--out/);
  for (const flags of [['--pilot','--matches','2'],['--seed','0'],['--rounds','0'],
    ['--map','Frimas','--package','x.cpmap'],['--pilot','--capture-only'],
    ['--policy','scripted','--model','candidate'],['--device','unknown']]) {
    assert.throws(()=>options([...args,...flags]));
  }
  await assert.rejects(run(options(args)),{code:'EEXIST'});
  assert.deepEqual(fs.readdirSync(dir),[]);
});

test('candidate must match the exported bytes and manifest before loading',t=>{
  const prefix=path.join(scratch(t),'policy');
  const payload=Buffer.alloc(8);
  const sha256=createHash('sha256').update(payload).digest('hex');
  fs.writeFileSync(prefix+'.bin',payload);
  fs.writeFileSync(prefix+'.json',JSON.stringify({format:'chokepoint.browser-policy.v1',bytes:8,sha256}));
  assert.equal(loadPolicy(prefix).hash,sha256);
  fs.writeFileSync(prefix+'.bin',Buffer.alloc(8,1));
  assert.throws(()=>loadPolicy(prefix),/manifest/);
});

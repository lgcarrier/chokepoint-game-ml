'use strict';

const {test} = require('node:test');
const assert = require('node:assert/strict');
const {mkdtemp, writeFile, rm} = require('node:fs/promises');
const {tmpdir} = require('node:os');
const {join} = require('node:path');
const {resolveMap, listMaps} = require('../ml/selfplay/maps.cjs');

const catalog = [
  {id: 'frontenac', names: {en: 'Frimas', fr: 'Frimas'}, variants: [
    {id: 'defusal', group: 'defusal'}, {id: 'vip', group: 'vip'},
    {id: 'mission', group: 'solo', objective: 'defusal'},
  ]},
  {id: 'pier', names: {en: 'Pier 9', fr: 'Quai 9'}, variants: [{id: 'hostage', group: 'hostage'}]},
  {id: 'range', names: {en: 'Range', fr: 'Stand'}, variants: [{id: 'practice', group: 'solo'}]},
];
const page = {evaluate: async () => catalog};

test('official matches support IDs, bilingual names and variant selection', async () => {
  const pilot = await resolveMap(page);
  assert.equal(pilot.kind, 'official');
  assert.equal(pilot.id, 'frontenac');
  assert.equal(pilot.variant, 'defusal');
  assert.deepEqual(await resolveMap(page, {map: 'Frimas'}), pilot);
  assert.equal((await resolveMap(page, {map: 'frontenac', variant: 'VIP'})).mode, 'vip');
  assert.equal((await resolveMap(page, {map: 'quai 9'})).mode, 'hostage');
  assert.deepEqual((await listMaps(page)).map(m => m.variant), ['defusal', 'vip', 'hostage']);
});

test('reject solo missions even when they run on a 5v5 controller', async () => {
  await assert.rejects(resolveMap(page, {variant: 'mission'}), /defusal, vip/);
  await assert.rejects(resolveMap(page, {map: 'range'}), /no 5v5/);
  await assert.rejects(resolveMap(page, {map: 'missing'}), /Unknown official map/);
  await assert.rejects(resolveMap(page, {map: 'pier', package: 'file.cpmap'}), /either/);
  await assert.rejects(resolveMap(page, {package: 'map.js'}), /\.cpmap/);
});

test('installed variants retain their own IDs, objective and package identity', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'cpml-maps-'));
  t.after(() => rm(dir, {recursive: true, force: true}));
  const file = join(dir, 'test.cpmap');
  await writeFile(file, '{}');
  const installed = {id: 'mod-test', names: {en: 'Test'}, version: '1.2.3', hash: 'a'.repeat(64),
    variants: [{id: 'remaster', objective: 'defusal', group: 'defusal'}]};
  let open = false;
  const input = {
    async setInputFiles(name) { assert.equal(name, file); open = true; },
    async evaluate(fn) { return fn.constructor.name === 'AsyncFunction' ? installed : undefined; },
    async dispose() { open = false; },
  };
  const local = {
    url: () => 'http://127.0.0.1:8768/#mods',
    evaluate: async () => 1024,
    evaluateHandle: async () => input,
  };
  const match = await resolveMap(local, {package: file, variant: 'remaster'});
  assert.deepEqual(match, {kind: 'community', id: 'mod-test', name: 'Test', version: '1.2.3',
    hash: installed.hash, variant: 'remaster', mode: 'defusal'});
  assert.equal(open, false);
  input.setInputFiles = async () => { throw Error('Invalid map'); };
  await assert.rejects(resolveMap(local, {package: file}), /Invalid map/);
  assert.equal(open, false);
  local.url = () => 'https://example.org/';
  await assert.rejects(resolveMap(local, {package: file}), /local Chokepoint/);
});

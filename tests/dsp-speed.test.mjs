import test from 'node:test';
import assert from 'node:assert/strict';
import {resample} from '../src/dsp.js';

// Direct evaluation of the original windowed sinc, independent of the phase cache.
function reference(x, from, to) {
 const cutoff = Math.min(1, to/from) * .94;
 const y = new Float32Array(Math.max(1, Math.floor(x.length * to / from)));
 for (let i = 0; i < y.length; i++) {
  const p = i * from / to, m = Math.floor(p);
  let sum = 0, norm = 0;
  for (let j = m - 15; j <= m + 16; j++) {
   if (j < 0 || j >= x.length) continue;
   const d = j - p;
   if (Math.abs(d) >= 16) continue;
   const a = Math.PI * d * cutoff;
   const w = (Math.abs(a) < 1e-8 ? cutoff : Math.sin(a) / (Math.PI * d)) *
             (.5 + .5 * Math.cos(Math.PI * d / 16));
   sum += x[j] * w;
   norm += w;
  }
  y[i] = norm ? sum / norm : 0;
 }
 return y;
}

function compare(x, from, to) {
 const actual = resample(x, from, to), expected = reference(x, from, to);
 assert.equal(actual.length, expected.length);
 for (let i = 0; i < actual.length; i++) {
  assert.ok(Math.abs(actual[i] - expected[i]) < 2e-7, `${from} → ${to} at sample ${i}`);
 }
}

test('mic and generator sample rates retain the original windowed-sinc response', () => {
 const x = Float32Array.from({length: 2963}, (_, i) =>
  .35 * Math.sin(.013 * i) + .25 * Math.cos(.00097 * i * i) + (i % 181 === 0 ? .4 : 0));
 const rates = [16000, 32000, 40000, 44100, 48000];
 for (const from of rates) for (const to of rates) {
  if (from === to) continue;
  compare(x, from, to);
  compare(x.subarray(31, 1158), from, to); // cached filter, different input boundaries
 }
 compare(x, 44117, 16000); // impractically large table
 compare(x, 32000.25, 48000); // fractional rate
 compare(x, 16000, 32000); // reuse after eviction
});

test('short and edge-truncated blocks retain gain and timing', () => {
 for (const n of [1, 2, 15, 16, 17, 31, 32, 33, 128]) {
  const x = new Float32Array(n).fill(.5);
  for (const [from, to] of [[48000, 16000], [16000, 44100], [40000, 48000]]) {
   const y = resample(x, from, to);
   assert.equal(y.length, Math.max(1, Math.floor(n * to / from)));
   assert.ok(y.every(v => v === .5));
   const edges = new Float32Array(n);
   edges[0] = 1;
   edges[n - 1] = -.5;
   compare(edges, from, to);
  }
 }
 const x = Float32Array.of(.25, -.125);
 const y = resample(x, 48000, 48000);
 assert.deepEqual(y, x);
 assert.notEqual(y.buffer, x.buffer);
});

test('downsampling suppresses high-frequency aliases', () => {
 const tone = hz => Float32Array.from({length: 4800}, (_, i) => Math.sin(2*Math.PI*hz*i/48000));
 const pass = resample(tone(1000), 48000, 16000);
 const stop = resample(tone(14000), 48000, 16000);
 const rms = x => Math.sqrt(x.slice(16,-16).reduce((sum, v) => sum + v*v, 0)/(x.length-32));
 assert.ok(rms(pass) > .69);
 assert.ok(rms(stop) < .01);
});

// node test_engine.mjs <dir with tokenizer.json + model/>  — greedy-decodes a few
// questions in JS (onnxruntime-node) and prints ids, for comparison with Python.
import { readFileSync } from "fs";
import { Tokenizer } from "./tokenizer.js";
import { Transliterator } from "./translit.js";
import { Engine } from "./engine.js";
import ort from "onnxruntime-node";  // npm install onnxruntime-node
const dir = process.argv[2];
const meta = JSON.parse(readFileSync(`${dir}/model/model.json`));
const bufs = [];
for (let i = 0; i < meta.parts; i++) bufs.push(readFileSync(`${dir}/model/junior_int8.part${i}`));
const session = await ort.InferenceSession.create(Buffer.concat(bufs));
const tok = new Tokenizer(JSON.parse(readFileSync(`${dir}/tokenizer.json`, "utf8")));
const eng = new Engine(ort, session, tok, meta);
const tr = new Transliterator(tok);
const qs = JSON.parse(process.argv[3] || '["नेपालको राजधानी कहाँ हो?"]');
const t0 = Date.now(); let n = 0;
const out = [];
for (const q of qs) {
  const a = await eng.reply(q, () => n++, { temperature: 0, maxNewTokens: 60, repetitionPenalty: 1.0 });
  out.push(a);
}
console.log(JSON.stringify(out));
console.error(`${n} tokens in ${(Date.now() - t0) / 1000}s (${(n / ((Date.now() - t0) / 1000)).toFixed(1)} tok/s)`);
console.error("translit:", tr.sentence("nepal ko rajdhani kaha ho?"), "|", tr.sentence("timi ko hau?"));

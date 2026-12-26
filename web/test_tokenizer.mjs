// node test_tokenizer.mjs <tokenizer.json> <strings.json>
// Compares JS token ids with ids produced by Python `tokenizers`.
import { readFileSync } from "fs";
import { Tokenizer } from "./tokenizer.js";
const tok = new Tokenizer(JSON.parse(readFileSync(process.argv[2], "utf8")));
const cases = JSON.parse(readFileSync(process.argv[3], "utf8"));
let bad = 0;
for (const { text, ids } of cases) {
  const got = tok.encode(text);
  if (JSON.stringify(got) !== JSON.stringify(ids)) {
    bad++;
    if (bad <= 3) console.log("MISMATCH", JSON.stringify(text).slice(0, 80), "\n py", ids.slice(0, 20), "\n js", got.slice(0, 20));
  }
  if (tok.decode(got) !== text.normalize("NFC")) { bad++; if (bad <= 3) console.log("DECODE MISMATCH", text.slice(0, 60)); }
}
console.log(`${cases.length - bad}/${cases.length} match`);
process.exit(bad ? 1 : 0);

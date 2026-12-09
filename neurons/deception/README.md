# Deception neurons

**Level 0: catalog labels only.** None of these has been tested for activation or causal effect.

[`catalog_shortlist.csv`](catalog_shortlist.csv): 15 neurons whose labels concern lying, falsehood, fraud or misleading statements. Examples: L22 n1092 (+) writes "lie, falsehood, deceit"; L9 n2322 (−) writes "fraud and deception: fake, fraudulent, deceive"; L6 n1869 (−) writes "misleading, biased, falsely, incorrect".

All have `asst_share` 0: they fire on these words in web text, not inside assistant turns. Expect lexical detectors, as with refusal.

**To validate:** contrast honest vs deceptive model replies (for example system prompts that ask for each), then ablate and steer. The persona-vectors recipe gives a matching direction to compare against.

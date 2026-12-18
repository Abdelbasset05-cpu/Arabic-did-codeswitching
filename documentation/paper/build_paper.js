// IEEE conference-format Word skeleton for the final paper.
// Yellow "WRITE" boxes = what to write in each section, in your own words (delete them when done).
const fs = require('fs');
const path = require('path');
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  BorderStyle, SectionType, LevelFormat, ShadingType, VerticalAlign,
} = require('docx');

const F = 'Times New Roman';
const K = '000000';
const FIG = path.join(__dirname, 'figures');
const pt = (n) => n * 2; // half-points

const run = (text, o = {}) => new TextRun({ text, font: F, color: K, size: pt(o.size || 10), bold: o.bold, italics: o.italics, smallCaps: o.smallCaps, superScript: o.sup });
// text with **bold** and _italic_ markup
const rich = (t, o = {}) => t.split(/(\*\*[^*]+\*\*|_[^_]+_)/).filter(Boolean).map((p) => {
  if (p.startsWith('**')) return run(p.slice(2, -2), { ...o, bold: true });
  if (p.startsWith('_') && p.endsWith('_') && p.length > 2) return run(p.slice(1, -1), { ...o, italics: true });
  return run(p, o);
});

const body = (t) => new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 202 }, spacing: { after: 0, line: 230, lineRule: 'exact' }, children: rich(t) });
const H1 = (t) => new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 160, after: 80 }, children: [run(t, { smallCaps: true })] });
const H2 = (t) => new Paragraph({ keepNext: true, spacing: { before: 100, after: 60 }, children: [run(t, { italics: true })] });

// --- the WRITE notes (yellow) ---
const NOTE_FILL = 'FFF2CC';
const noteHead = (t) => new Paragraph({ keepNext: true, shading: { type: ShadingType.CLEAR, fill: NOTE_FILL, color: 'auto' }, spacing: { before: 40, after: 20 },
  children: [run('✎ WRITE: ', { size: 8.5, bold: true }), ...rich(t, { size: 8.5, italics: true })] });
const note = (t, lvl = 0) => new Paragraph({ numbering: { reference: 'notes', level: lvl }, shading: { type: ShadingType.CLEAR, fill: NOTE_FILL, color: 'auto' },
  spacing: { after: 10, line: 210, lineRule: 'exact' }, children: rich(t, { size: 8.5 }) });
const notes = (head, items) => [noteHead(head), ...items.map((it) => (Array.isArray(it) ? note(it[0], 1) : note(it)))];

// --- tables (IEEE: caption above, 8 pt) ---
const thin = { style: BorderStyle.SINGLE, size: 4, color: K };
const none = { style: BorderStyle.NONE, size: 0, color: 'FFFFFF' };
function table(num, title, header, rows, widths, opts = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const fs = opts.fs || 8;
  const cell = (t, i, r, isHead) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    margins: { top: 20, bottom: 20, left: 50, right: 50 },
    borders: { top: isHead ? thin : none, bottom: (isHead || r === rows.length - 1) ? thin : none, left: none, right: none },
    children: [new Paragraph({ alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, spacing: { after: 0 },
      children: rich(String(t), { size: fs, bold: isHead }) })],
  });
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 }, children: [run(`TABLE ${num}`, { size: 8 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { after: 60 }, children: [run(title, { size: 8, smallCaps: true })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, alignment: AlignmentType.CENTER,
      rows: [new TableRow({ tableHeader: true, children: header.map((h, i) => cell(h, i, -1, true)) }),
        ...rows.map((r, ri) => new TableRow({ children: r.map((t, i) => cell(t, i, ri, false)) }))] }),
    ...(opts.foot ? [new Paragraph({ spacing: { before: 30, after: 100 }, children: rich(opts.foot, { size: 7 }) })] : [new Paragraph({ spacing: { after: 80 }, children: [] })]),
  ];
}
const figure = (file, w, h, caption) => [
  new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 100, after: 40 },
    children: [new ImageRun({ type: 'png', data: fs.readFileSync(path.join(FIG, file)), transformation: { width: w, height: h },
      altText: { title: caption, description: caption, name: file } })] }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 }, children: rich(caption, { size: 8 }) }),
];

const COL = 5040; // one column = 3.5 in
const kids1 = [
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
    children: [run('Robust Arabic Dialect Identification Under Code-Switching: Character-Level vs. Subword Transformers', { size: 24 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [run('Riyad El Bannay and Mehdi Nassib', { size: 11 })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 0 }, children: [run('School of Science and Engineering, Al Akhawayn University in Ifrane, Morocco', { size: 10, italics: true })] }),
  new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: [run('[Riyad’s email], M.Nassib@aui.ma', { size: 10 })] }),
];

const k = []; // two-column body
// ---------------- Abstract ----------------
k.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 60 }, children: [run('Abstract', { size: 9, bold: true, italics: true }), run('—[Write your abstract here: 150–200 words, one paragraph.]', { size: 9, bold: true })] }));
k.push(...notes('the abstract last, as one paragraph (150–200 words), in this order:', [
  '**Problem:** Moroccans mix French and English into Darija, but dialect identification (DID) models are trained on clean, monolingual Arabic text.',
  '**What you did:** compared an n-gram SVM, AraBERT (subword), CANINE (character, pretrained) and Char-TF (your character transformer, trained from scratch) on MADAR Corpus-6 (6 varieties), then tested every model on 230 paired Darija sentences (original vs. French/English code-switched), 3 seeds, exact McNemar test.',
  '**Main finding:** clean macro-F1 SVM 92.4, AraBERT 90.7, CANINE 89.8, Char-TF 82.7. Under code-switching AraBERT loses nothing (+0.9), CANINE −2.5, Char-TF −12.0 → the hypothesis that character models are more robust is **not supported**.',
  '**Why + fix:** robustness depends on whether a model has seen similar material; 38% of the mixed characters are unknown to Char-TF. Code-switching augmentation reduces its drop from −12.0 to −2.6 and raises clean macro-F1 to 85.7.',
]));
k.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 60, after: 120 }, children: [run('Index Terms', { size: 9, bold: true, italics: true }), run('—Arabic dialect identification, code-switching, Moroccan Darija, character-level transformers, robustness, data augmentation', { size: 9, bold: true })] }));

// ---------------- I. Introduction ----------------
k.push(H1('I. Introduction'));
k.push(body('[Your text here.]'));
k.push(...notes('about 450 words, 4 paragraphs.', [
  '**¶1 Motivation.** Dialect identification is the first step before translation, moderation or speech systems. In Morocco, mixing Darija with French or English inside one sentence is the normal way people write online (give the example: عافاك صرف هاد الين لجنيهات → “عافاك صرف هاد les yens ل des livres” / “… ال yen ل pounds”). Cite the code-switching survey [14].',
  '**¶2 Problem statement.** Training corpora such as MADAR [3] are clean, Arabic-script only. Nobody measures how much DID models lose when Latin-script words appear. Character-level, token-free models are often said to be more robust because no word is ever unknown [5], [15] — this has not been tested for Arabic dialects under code-switching.',
  '**¶3 Research questions.** RQ1: on clean text, how do character-level and subword models compare? RQ2: when French or English words are inserted, how much Darija recall does each model lose? H1: models that read letter by letter lose less.',
  '**¶4 Contributions (as a short list):** (1) a paired test set of 230 code-switched Darija sentences built from the MADAR test split; (2) a controlled comparison of four models, including our own Char-TF as a no-pretraining control for CANINE, 3 seeds, exact McNemar tests; (3) H1 is rejected, and we explain why; (4) a fix — code-switching augmentation — that cuts Char-TF’s drop from −12.0 to −2.6 points. End with one sentence on how the paper is organized.',
]));

// ---------------- II. Related Work ----------------
k.push(H1('II. Related Work'));
k.push(H2('A. Arabic dialect identification'));
k.push(body('[Your text here.]'));
k.push(...notes('about 100 words.', [
  'Salameh et al. [11]: fine-grained DID on MADAR, 25 cities + MSA; character/word n-gram features with language-model scores; 67.9% accuracy on 26 classes, above 90% with 16-word inputs → n-grams are a strong baseline.',
  'MADAR shared task [4] and NADI 2023 [1]: DID stays hard, best systems fine-tune pretrained transformers (e.g., MARBERT); all data is Arabic script.',
  'ALDi [9]: dialectness is a continuous scale, not a binary label; their preprocessing even _deletes_ Latin letters — the code-switched words we study are usually thrown away.',
]));
k.push(H2('B. Pretrained models for Arabic and Darija'));
k.push(body('[Your text here.]'));
k.push(...notes('about 80 words.', [
  'BERT [6] → AraBERT [2]: WordPiece subwords, pretrained mostly on MSA.',
  'DarijaBERT [8]: first BERT for Darija, with Arabic-script, Arabizi and mixed versions — shows Darija is written in both scripts.',
  'Atlas-Chat [12]: LLMs adapted to Darija (2025) — recent interest, but evaluated on monolingual tasks, not on DID under code-switching.',
]));
k.push(H2('C. Character-level and token-free models'));
k.push(body('[Your text here.]'));
k.push(...notes('about 70 words.', [
  'CANINE [5]: reads Unicode characters, no vocabulary, pretrained on 104 languages. ByT5 [15]: byte-level, reported to be more robust to noise and spelling variation.',
  'This is where H1 comes from; but robustness was measured on noise/typos, not on inserted words from another language and script.',
]));
k.push(H2('D. Code-switching and augmentation'));
k.push(body('[Your text here.]'));
k.push(...notes('about 70 words + point to Table I.', [
  'Winata et al. [14]: survey of 400+ code-switching papers; data is scarce, Arabic–French/English is under-studied.',
  'CoSDA-ML [10]: dynamically replaces words with translations during fine-tuning to improve cross-lingual transfer — the same idea as our fix, applied here to DID.',
  '**Gap (end of section):** no work measures, with paired sentences and significance tests, how character vs. subword DID models degrade under Darija–French/English code-switching, nor tests a fix. Refer to Table I.',
]));
k.push(...table('I', 'Related work and what it leaves open',
  ['Work', 'Focus', 'Code-switched test?', 'Open point for us'],
  [['Salameh et al. [11]', 'DID, 26 classes, n-grams', 'No', 'Clean MADAR text only'],
    ['NADI 2023 [1]', 'DID shared task, tweets', 'No', 'Arabic script only'],
    ['ALDi [9]', 'Level of dialectness', 'No', 'Removes Latin letters'],
    ['AraBERT [2]', 'Arabic BERT (subword)', 'No', 'Mostly MSA pretraining'],
    ['DarijaBERT [8]', 'Darija BERT, Arabizi', 'Partly (mixed model)', 'Not evaluated for DID'],
    ['CANINE [5], ByT5 [15]', 'Token-free models', 'No', 'Robustness to noise, not CS'],
    ['CoSDA-ML [10]', 'CS augmentation', 'Synthetic', 'Cross-lingual tasks, not DID'],
    ['**This work**', 'DID under CS', '**Yes, 230 pairs**', 'Paired test + fix']],
  [1250, 1300, 1050, 1440]));

// ---------------- III. Materials and Methods ----------------
k.push(H1('III. Materials and Methods'));
k.push(H2('A. Data acquisition and preprocessing'));
k.push(body('[Your text here.]'));
k.push(...notes('about 250 words.', [
  '**MADAR Corpus-6 [3]:** the same travel sentences (BTEC) translated into Beirut, Cairo, Doha, Rabat (Darija), Tunis and MSA, so a model must learn the variety, not the topic. 9,000 / 1,000 / 2,000 sentences per class = 54,000 train, 6,000 dev, 12,000 test; perfectly balanced; about 31 characters per sentence. Research-only licence (not redistributed).',
  '**Cleaning (same for every model):** remove tashkeel (U+0610–U+061A, U+064B–U+065F, U+0670) and tatweel; collapse spaces; _keep_ alef forms (أ إ آ), ة and ى because spelling habits can signal the variety.',
  '**Tashkeel check (exp04):** only 3.1% of sentences contain tashkeel (0.12% of characters, mostly MSA); SVM macro-F1 changes by +0.07 points when it is kept → the choice does not affect the conclusions.',
  '**Code-switched test set:** 115 Darija sentences from the MADAR **test** split, each rewritten twice by native speakers — once with French, once with English insertions, as Moroccans write online → 230 pairs. On average 40% of the words are in Latin script (French 38%, English 41%). Leakage check: none of the originals is in the training split.',
]));
k.push(H2('B. Models and architectural choices'));
k.push(body('[Your text here.]'));
k.push(...notes('about 250 words + Fig. 1.', [
  '**N-gram SVM:** TF-IDF over character 1–5-grams within word boundaries (400k features), linear SVM — the classic strong baseline [11].',
  '**AraBERT v02 [2]:** subword (WordPiece) BERT; we add a 6-way classification layer and fine-tune the whole model.',
  '**CANINE-s [5]:** character transformer with no vocabulary, pretrained on 104 languages; fine-tuned the same way.',
  '**Char-TF (ours, Fig. 1):** written layer by layer in PyTorch, no pretraining. Characters (57-symbol vocabulary: every character seen ≥2 times in training + PAD + UNK, max 128) → character + position embeddings (d = 128) → 2 pre-LayerNorm encoder blocks with hand-written 4-head self-attention (padding mask) and a 256-unit GELU feed-forward layer, both with residual connections [13] → mean pooling over real characters → linear layer. 289,670 parameters (AraBERT ≈ 135M).',
  '**Why this design:** same input as CANINE but no pretraining, so CANINE vs. Char-TF isolates the effect of pretraining; deliberately small because MADAR has only 54k short sentences; fast enough (≈8 min) for 3 seeds. Note: Latin letters are not in its vocabulary — they all become UNK.',
]));
k.push(...figure('fig1_chartf_architecture.png', 331, 192,
  'Fig. 1. Char-TF, our character-level transformer (289,670 parameters, trained from scratch). Left: full model; right: one of the two identical encoder blocks.'));
k.push(H2('C. Training and hyperparameter tuning'));
k.push(body('[Your text here.]'));
k.push(...notes('about 150 words + Table II.', [
  'Settings in Table II. Every model is trained 3 times (seeds 42, 43, 44) on a free Kaggle T4 GPU; we report mean ± standard deviation. The SVM is deterministic → one run.',
  'The best epoch (and the SVM’s C, chosen among 0.1, 0.3, 1 → C = 1) is selected on the **dev** set by macro-F1; the test sets are never used for any choice.',
  'Char-TF details: AdamW (weight decay 0.01), linear warm-up over 5% of steps then linear decay, gradient clipping 1.0, dropout 0.1, early stopping after 5 epochs without dev improvement. All three seeds used the full 40 epochs (still improving).',
  'Be honest about tuning: transformers used standard settings from the literature; CANINE’s learning rate was not tuned (limitation). Run time per model: SVM 0.2 min, AraBERT 13 min, CANINE 21 min, Char-TF 8 min.',
]));
k.push(...table('II', 'Training setup',
  ['Model', 'Input (max length)', 'Pretraining', 'Training'],
  [['N-gram SVM', 'Char 1–5-grams, TF-IDF', 'None', 'C = 1 (dev)'],
    ['AraBERT v02', 'WordPiece (64)', 'Arabic, mostly MSA', '3 ep., lr 2e-5, bs 32'],
    ['CANINE-s', 'Unicode chars (160)', '104 languages', '4 ep., lr 5e-5, bs 32'],
    ['Char-TF (ours)', '57 chars (128)', 'None', '≤40 ep., lr 1e-3, bs 128']],
  [1080, 1330, 1180, 1450], { foot: 'ep. = epochs; lr = learning rate; bs = batch size. Best epoch chosen on the development set.' }));
k.push(H2('D. Evaluation'));
k.push(body('[Your text here.]'));
k.push(...notes('about 150 words.', [
  '**Clean text:** macro-F1 over the 6 varieties (each variety counts equally).',
  '**Code-switching:** every sentence of the set is Darija, so we report **Darija recall** — the share still labelled Rabat — on the original and on the code-switched version of the _same_ sentence. Only the switching differs inside a pair, so the change is caused by it.',
  '**Significance:** exact McNemar test [7] on the paired outcomes. b = right before/wrong after (“broke”), c = wrong before/right after (“fixed”). Under H0 each changed pair is a fair coin flip: p = 2·P(X ≤ min(b, c)), X ~ Binomial(b + c, 0.5). Reported per seed and pooled over seeds (pooled is optimistic, so per-seed results matter more).',
]));
k.push(H2('E. Code-switching augmentation (the fix)'));
k.push(body('[Your text here.]'));
k.push(...notes('about 150 words.', [
  'At every epoch, 50% of the training sentences — in **all six varieties equally**, so the model cannot learn “Latin letters = Darija” — get 20–50% of their words replaced by French or English words (one language per sentence), like CoSDA-ML [10]. The dev set stays clean.',
  'Word lists: generic everyday/travel words written by hand (268 French, 256 English). **Every word that appears in the 230 test sentences is removed first** → 227 French and 211 English words; the model never sees a test word. The Latin letters of these lists are added to the vocabulary (57 → 93 symbols).',
  'Two controls: (i) a test-time alternative with no retraining: delete every Latin-script word before classifying (“strip Latin”); (ii) a synthetic code-switched version of the whole clean test set (all varieties, every second sentence mixed) to check that other varieties are not pushed toward Darija. The SVM is also retrained on one augmented copy.',
]));

// ---------------- IV. Results and Discussion ----------------
k.push(H1('IV. Results and Discussion'));
k.push(H2('A. Clean text (RQ1)'));
k.push(body('[Your text here.]'));
k.push(...notes('about 150 words + Table III.', [
  'The simple SVM is best (92.4), then AraBERT 90.7, CANINE 89.8, Char-TF 82.7 — same ranking across seeds.',
  'MSA is the easiest variety for every model (95–98 F1); Cairo and Doha are hardest (Doha attracts most confusions).',
  'Interpretation: sentences are short and varieties differ mainly in small function words and affixes that character n-grams capture directly. CANINE vs. Char-TF (same input) shows that pretraining is worth about 7 points.',
]));
k.push(...table('III', 'Clean MADAR test set: macro-F1 and F1 per variety (%)',
  ['Model', 'Macro-F1', 'BEI', 'CAI', 'DOH', 'MSA', 'RAB', 'TUN'],
  [['N-gram SVM', '**92.4**', '91.2', '90.0', '89.9', '98.1', '93.3', '91.9'],
    ['AraBERT', '90.7 ± 0.1', '89.2', '88.1', '87.6', '96.1', '92.7', '90.5'],
    ['CANINE-s', '89.8 ± 0.2', '88.0', '87.2', '86.3', '97.5', '91.0', '88.6'],
    ['Char-TF', '82.7 ± 1.7', '80.7', '78.1', '78.2', '95.1', '83.7', '80.2']],
  [980, 900, 530, 530, 530, 530, 530, 510], { fs: 7.5, foot: 'Mean ± std over 3 seeds (SVM: one deterministic run); 12,000 test sentences.' }));
k.push(H2('B. Robustness to code-switching (RQ2)'));
k.push(body('[Your text here.]'));
k.push(...notes('about 250 words + Table IV + Fig. 2.', [
  'Darija recall original → code-switched: SVM 96.5 → 95.2 (−1.3, n.s.); AraBERT 93.0 → 93.9 (+0.9, n.s. in all seeds); CANINE 90.7 → 88.3 (−2.5, significant in 2/3 seeds); Char-TF 85.2 → 73.2 (−12.0, significant in 3/3 seeds; worst seed −21.3: 49 broke, 0 fixed).',
  '**→ H1 is not supported:** the character-level models lose the most.',
  'French vs. English: English hurts more for every model, but the gap is only clear for CANINE (0.0 vs. −4.9; the English drop is significant in 2/3 seeds). AraBERT’s +2.6 with French is significant only when seeds are pooled (p = 0.035), in no single seed → treat as no change.',
  'Where errors go: 36–53% of misclassified mixed sentences go to Tunisian (the other Maghrebi variety, which also mixes in French) for every model; Char-TF sends 43% to Doha. Interpretation (hedged): French co-occurs with Maghrebi Arabic in real text, English with all varieties.',
]));
k.push(...table('IV', 'Darija recall (%) before and after code-switching',
  ['Model', 'Orig.', 'CS', 'Change', '+FR', '+EN', 'Sig.'],
  [['N-gram SVM', '96.5', '95.2', '−1.3', '−0.9', '−1.7', '0/1'],
    ['AraBERT', '93.0', '93.9', '+0.9 ± 0.4', '+2.6', '−0.9', '0/3'],
    ['CANINE-s', '90.7', '88.3', '−2.5 ± 2.9', '0.0', '−4.9', '2/3'],
    ['Char-TF', '85.2', '73.2', '**−12.0 ± 8.1**', '−11.6', '−12.5', '3/3']],
  [980, 560, 560, 1000, 620, 620, 700], { fs: 7.5, foot: '230 pairs (115 French, 115 English). Change in points, mean ± std over seeds. Sig. = seeds where the exact McNemar test gives p < 0.05.' }));
k.push(...figure('fig2_codeswitch_recall.png', 331, 189,
  'Fig. 2. Darija recall on the original and code-switched version of the same 230 sentences (mean ± std over 3 seeds). Right of the dashed line: Char-TF trained with code-switching augmentation (Section IV-D).'));
k.push(H2('C. Why character-level models are fragile'));
k.push(body('[Your text here.]'));
k.push(...notes('about 150 words.', [
  'Key idea: what matters is not characters vs. subwords but how a model handles material it never saw.',
  '**Ignore:** the SVM’s unseen n-grams carry no weight, so the remaining Darija n-grams decide. **Dilute:** AraBERT splits a foreign word into a few pieces and the Arabic context dominates (≈60% of each mixed sentence is still Darija). **Must process every letter:** CANINE and Char-TF encode each Latin letter; Latin script never appears in MADAR, and for Char-TF 38% of the characters of the mixed sentences become UNK.',
  'Pretraining softens this: CANINE (Latin script seen in pretraining) loses 2.5 points, Char-TF 12 — same input, different prior exposure.',
]));
k.push(H2('D. Fixing the drop with code-switching augmentation'));
k.push(body('[Your text here.]'));
k.push(...notes('about 200 words + Table V.', [
  'Char-TF recall on code-switched Darija: 73.2 → 86.4; the drop shrinks from −12.0 to −2.6 ± 1.3 (close to CANINE). Direct comparison on the same sentences and seed: p < 0.001 in all three seeds (only-after-right vs. only-before-right: 55/0, 19/3, 27/7).',
  'A small residual drop remains (pooled p = 0.033). Unknown characters fall from 38% to 0.5%. Clean macro-F1 even rises to 85.7 ± 0.3 and seed variance shrinks (±1.7 → ±0.3) → acts as a regularizer too.',
  'Not a shortcut: on the synthetic all-variety test only 4.1% of mixed non-Darija sentences are labelled Darija (3.2% before).',
  'The simpler fix (delete Latin words) only reaches 79.6. The SVM gains nothing from augmentation (already robust: −1.3 → 0.0, clean 92.4 → 92.2).',
]));
k.push(...table('V', 'Char-TF with and without the fix',
  ['Char-TF variant', 'Clean F1', 'CS recall', 'Change', 'UNK', 'Other→RAB'],
  [['Trained on clean text', '82.7 ± 1.7', '73.2 ± 8.9', '−12.0', '38.0%', '3.2%'],
    ['+ strip Latin at test time', '82.7 ± 1.7', '79.6 ± 1.5', '—', '—', '—'],
    ['+ CS augmentation', '**85.7 ± 0.3**', '**86.4 ± 0.7**', '**−2.6**', '0.5%', '4.1%']],
  [1280, 760, 800, 660, 480, 1060], { fs: 7.5, foot: 'Mean ± std over 3 seeds. UNK = share of code-switched characters unknown to the model. Other→RAB = share of synthetic code-switched non-Darija sentences labelled Darija.' }));
k.push(H2('E. Limitations'));
k.push(body('[Your text here.]'));
k.push(...notes('about 100 words.', [
  'Small test set (115 sentences, 230 pairs) from one domain (travel phrases); rewrites were made for the study, not collected from real chats.',
  'Pooled McNemar tests are optimistic: each original appears in two pairs and seeds are pooled — that is why per-seed results are reported.',
  'Augmentation tested only on Char-TF (and the SVM); CANINE’s learning rate was not tuned; Arabizi (Darija in Latin letters) is not covered.',
]));

// ---------------- V. Conclusion ----------------
k.push(H1('V. Conclusion'));
k.push(body('[Your text here.]'));
k.push(...notes('about 150 words.', [
  'Answer RQ1 (n-gram SVM best on clean text; pretraining worth ≈7 points) and RQ2 (subword model most robust, character models most fragile → H1 rejected).',
  'Main lesson: robustness depends on whether a model has seen similar material — through pretraining or through its training data — more than on how it splits text.',
  'The weakness is fixable: code-switching augmentation recovers most of the loss without test leakage or a Darija shortcut.',
  'Future work: real code-switched chat data, Arabizi, applying the augmentation to CANINE and AraBERT, more Maghrebi varieties.',
]));

// ---------------- AI acknowledgment ----------------
k.push(H1('Acknowledgment of Generative AI Use'));
k.push(body('[Your text here.]'));
k.push(...notes('3–4 honest sentences (required by the guidelines). Say exactly what you used it for, e.g.:', [
  'Which tool (e.g., Claude) and for what: writing and debugging code, organizing the repository, making figures, refining the wording of paragraphs you drafted.',
  'That all experiments were run by you, every number was checked against the result files, and the text was written and edited by the authors.',
]));

// ---------------- References (IEEE style, alphabetical) ----------------
k.push(H1('References'));
const refs = [
  'M. Abdul-Mageed, A. Elmadany, C. Zhang, E. M. B. Nagoudi, H. Bouamor, and N. Habash, “NADI 2023: The fourth nuanced Arabic dialect identification shared task,” in _Proc. ArabicNLP_, Singapore, 2023, pp. 600–613.',
  'W. Antoun, F. Baly, and H. Hajj, “AraBERT: Transformer-based model for Arabic language understanding,” in _Proc. 4th Workshop on Open-Source Arabic Corpora and Processing Tools (OSACT)_, Marseille, France, 2020, pp. 9–15.',
  'H. Bouamor _et al._, “The MADAR Arabic dialect corpus and lexicon,” in _Proc. 11th Int. Conf. Language Resources and Evaluation (LREC)_, Miyazaki, Japan, 2018, pp. 3387–3396.',
  'H. Bouamor, S. Hassan, and N. Habash, “The MADAR shared task on Arabic fine-grained dialect identification,” in _Proc. 4th Arabic Natural Language Processing Workshop (WANLP)_, Florence, Italy, 2019, pp. 199–207.',
  'J. H. Clark, D. Garrette, I. Turc, and J. Wieting, “CANINE: Pre-training an efficient tokenization-free encoder for language representation,” _Trans. Assoc. Comput. Linguistics_, vol. 10, pp. 73–91, 2022.',
  'J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “BERT: Pre-training of deep bidirectional transformers for language understanding,” in _Proc. NAACL-HLT_, Minneapolis, MN, USA, 2019, pp. 4171–4186.',
  'T. G. Dietterich, “Approximate statistical tests for comparing supervised classification learning algorithms,” _Neural Computation_, vol. 10, no. 7, pp. 1895–1923, 1998.',
  'K. Gaanoun, A. M. Naira, A. Allak, and I. Benelallam, “DarijaBERT: A step forward in NLP for the written Moroccan dialect,” _Int. J. Data Science and Analytics_, 2024, doi: 10.1007/s41060-023-00498-2.',
  'A. Keleg, S. Goldwater, and W. Magdy, “ALDi: Quantifying the Arabic level of dialectness of text,” in _Proc. EMNLP_, Singapore, 2023, pp. 10597–10611.',
  'L. Qin, M. Ni, Y. Zhang, and W. Che, “CoSDA-ML: Multi-lingual code-switching data augmentation for zero-shot cross-lingual NLP,” in _Proc. IJCAI_, 2020, pp. 3853–3860.',
  'M. Salameh, H. Bouamor, and N. Habash, “Fine-grained Arabic dialect identification,” in _Proc. 27th Int. Conf. Computational Linguistics (COLING)_, Santa Fe, NM, USA, 2018, pp. 1332–1344.',
  'G. Shang _et al._, “Atlas-Chat: Adapting large language models for low-resource Moroccan Arabic dialect,” in _Proc. 1st Workshop on Language Models for Low-Resource Languages (LoResLM)_, Abu Dhabi, UAE, 2025, pp. 9–30.',
  'A. Vaswani _et al._, “Attention is all you need,” in _Proc. Advances in Neural Information Processing Systems (NeurIPS)_, 2017, pp. 5998–6008.',
  'G. I. Winata, A. F. Aji, Z.-X. Yong, and T. Solorio, “The decades progress on code-switching research in NLP: A systematic survey on trends and challenges,” in _Findings of the Association for Computational Linguistics: ACL 2023_, Toronto, Canada, 2023, pp. 2936–2978.',
  'L. Xue _et al._, “ByT5: Towards a token-free future with pre-trained byte-to-byte models,” _Trans. Assoc. Comput. Linguistics_, vol. 10, pp. 291–306, 2022.',
];
refs.forEach((r, i) => k.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, indent: { left: 360, hanging: 360 }, spacing: { after: 20, line: 190, lineRule: 'exact' },
  children: [run(`[${i + 1}]\t`, { size: 8 }), ...rich(r, { size: 8 })], tabStops: [{ type: 'left', position: 360 }] })));

const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1440, left: 900, right: 900 } };
const doc = new Document({
  creator: 'Riyad El Bannay, Mehdi Nassib',
  title: 'Robust Arabic Dialect Identification Under Code-Switching',
  styles: { default: { document: { run: { font: F, size: pt(10), color: K } } } },
  numbering: { config: [{ reference: 'notes', levels: [
    { level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 220, hanging: 160 } } } },
    { level: 1, format: LevelFormat.BULLET, text: '–', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 440, hanging: 160 } } } }] }] },
  sections: [
    { properties: { page }, children: kids1 },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: 360, equalWidth: true } }, children: k },
  ],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(process.argv[2], b); console.log('written', process.argv[2]); });

const fs = require("fs");
const path = require("path");
const sizeOf = (p) => { // read PNG dimensions
  const b = fs.readFileSync(p); return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
};
const {
  Document, Packer, Paragraph, TextRun, ImageRun, HeadingLevel, AlignmentType, Table, TableRow,
  TableCell, WidthType, ShadingType, BorderStyle, Footer, PageNumber, LevelFormat, ExternalHyperlink,
  PageBreak, TableOfContents,
} = require("docx");

const FIG = "/home/claude/claimcheck-fake-news/reports/figures/";
const FONT = "Calibri";
let figNo = 0, tabNo = 0;

const p = (text, opts = {}) => new Paragraph({
  spacing: { after: 120, line: 276 }, alignment: opts.align || AlignmentType.JUSTIFIED,
  children: runs(text), ...opts.para,
});
// **bold** and *italic* inline markup
function runs(text) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun(text.slice(last, m.index)));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20 }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun(text.slice(last)));
  return out;
}
const h1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const h2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const bullet = (t) => new Paragraph({ numbering: { reference: "bul", level: 0 }, spacing: { after: 60, line: 264 }, children: runs(t) });

function fig(file, caption, widthPx = 600) {
  const { w, h } = sizeOf(FIG + file);
  const width = Math.min(widthPx, 600), height = Math.round(width * h / w);
  figNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: fs.readFileSync(FIG + file), transformation: { width, height },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 },
      children: [new TextRun({ text: `Figure ${figNo}. `, bold: true, size: 19, color: "444444" }),
                 new TextRun({ text: caption, italics: true, size: 19, color: "444444" })] }),
  ];
}

const border = { style: BorderStyle.SINGLE, size: 4, color: "BBBBBB" };
const borders = { top: border, bottom: border, left: border, right: border };
function table(caption, header, rows, widths, boldRow = -1) {
  tabNo += 1;
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, isHead, bold) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA },
    shading: isHead ? { fill: "E8EEF7", type: ShadingType.CLEAR, color: "auto" } : (bold ? { fill: "F3F0FC", type: ShadingType.CLEAR, color: "auto" } : undefined),
    margins: { top: 50, bottom: 50, left: 90, right: 90 },
    children: [new Paragraph({ alignment: (i === 0 || String(t).length > 22) ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: [new TextRun({ text: String(t), bold: isHead || bold, size: 18 })] })],
  });
  return [
    new Paragraph({ spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new TextRun({ text: `Table ${tabNo}. `, bold: true, size: 19, color: "444444" }),
                 new TextRun({ text: caption, italics: true, size: 19, color: "444444" })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths,
      rows: [new TableRow({ tableHeader: true, children: header.map((t, i) => cell(t, i, true)) }),
             ...rows.map((r, ri) => new TableRow({ children: r.map((t, i) => cell(t, i, false, ri === boldRow)) }))] }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
}

const link = (url) => new ExternalHyperlink({ link: url, children: [new TextRun({ text: url, style: "Hyperlink" })] });
const field = (label, value, isLink = false) => new Paragraph({ spacing: { after: 100 }, children: [
  new TextRun({ text: label + ": ", bold: true }), isLink ? link(value) : new TextRun({ text: value, highlight: value.startsWith("<") ? "yellow" : undefined })] });

// ------------------------------------------------------------------ content
const body = [];

// ---------- Title page
body.push(
  new Paragraph({ spacing: { before: 1400, after: 120 }, children: [new TextRun({ text: "M516 Business Project in Big Data & AI", size: 24, color: "666666" })] }),
  new Paragraph({ heading: HeadingLevel.TITLE, children: [new TextRun("ClaimCheck")] }),
  new Paragraph({ spacing: { after: 600 }, children: [new TextRun({ text: "AI triage of political claims for a fact-checking desk: detecting and mitigating fake news", size: 30, color: "333333" })] }),
  field("Student name", "<YOUR FULL NAME>"),
  field("Student ID", "<YOUR STUDENT ID>"),
  field("Programme / Module", "M516 Business Project in Big Data & AI, Gisma University of Applied Sciences"),
  field("Lecturer", "Dr Christoph Metzner"),
  field("GitHub repository", "<https://github.com/YOUR-USERNAME/claimcheck-fake-news>"),
  field("Video demonstration", "<https://youtu.be/YOUR-VIDEO>"),
  new Paragraph({ spacing: { after: 100 }, children: [new TextRun({ text: "Dataset (direct URL): ", bold: true }), link("https://raw.githubusercontent.com/Tariq60/LIAR-PLUS/master/dataset/tsv/train2.tsv")] }),
  new Paragraph({ spacing: { after: 100 }, children: [new TextRun({ text: "(validation and test splits: same folder, val2.tsv and test2.tsv)", size: 20, color: "555555" })] }),
  field("Submission date", "<DD Month 2027>"),
  field("Word count", "approx. 2,300 (excluding title page, captions, tables and references)"),
  new Paragraph({ children: [new PageBreak()] }),
);

// ---------- Executive summary
body.push(h1("Executive summary"));
body.push(p("**Recommendation: pilot ClaimCheck for eight weeks to order a fact-checking desk's weekly queue of claims.**"));
body.push(p("Fact-checkers can verify only a small share of the claims politicians make. I built ClaimCheck, an application that reads each incoming claim, estimates how likely professional fact-checkers are to rate it false, explains why, and places the riskiest claims at the top of the queue. Humans still decide what to check and every verdict."));
body.push(p("On 1,262 PolitiFact claims the model had never seen, 70% of the claims in the top fifth of its ranking were false (95% interval 64–75%), against 44% when choosing at random. For a desk checking 50 of 250 claims a week, that is about 13 more false claims debunked every week with the same team."));
body.push(p("The project also shows how easily this task is overstated: two fields in the public dataset leak the answer and would have produced a misleading score of 0.83 instead of an honest 0.71. The main limitations are the age and origin of the data (US claims, 2007–2016) and an unequal flag rate between parties, which the pilot must monitor."));

// ---------- 1 Introduction
body.push(h1("1  Introduction"));
body.push(p("False news spreads further and faster online than true news (Vosoughi, Roy and Aral, 2018), while professional fact-checking is slow, manual work (Graves, 2016). Newsrooms therefore face a triage problem: which of the many claims made each week deserve scarce research time? Automated fact-checking research has called this *check-worthiness* (Hassan *et al.*, 2017). This project addresses the brief's topic *Detecting and Mitigating Fake News*, focusing on its first aim, detection with higher precision, and touching the second, teaching users to judge truthfulness, through a teaching mode in the application."));
body.push(p("The work followed the module's weekly structure; each session's activities are answered in the repository's `weeks/` folder. In Week 1 the problem was defined before any model (Wirth and Hipp, 2000) (Table 1)."));
body.push(...table("Four-part problem statement (Week 1).", ["Part", "Statement"], [
  ["Context", "A fact-checking desk receives about 250 check-worthy political claims a week and can verify about 50 (20%)."],
  ["Problem", "Claims are chosen by intuition, so many false claims are never checked while effort goes to claims that prove true."],
  ["Objective", "Rank each incoming claim by its probability of being rated pants-fire, false or barely-true."],
  ["Success metric", "On untouched test data, at least 60% of the top 20% are false (random: ~44%), beating a text-only baseline."],
], [1900, 7126]));
body.push(p("The customer is the desk's researchers; the sponsor is the editor-in-chief; readers are affected stakeholders who need fair treatment. The *Won't* list kept the scope realistic: no automatic verdicts published to readers, no social-media scraping, and no study of human trust in AI, which would need participants and ethics approval."));

// ---------- 2 System architecture
body.push(h1("2  System architecture"));
body.push(p("The design (Week 3) follows the five components of ingestion, storage, processing, modelling and serving, each a separate Python module whose outputs are written to disk (Figure 1). All parameters and business assumptions live in `config.yaml`."));
body.push(...fig("fig_architecture.png", "System architecture: five components, labelled with what moves between them and how often."));
body.push(h2("2.1  Data"));
body.push(p("The data is **LIAR-PLUS** (Alhindi, Petridis and Muresan, 2018), which extends the LIAR benchmark (Wang, 2017): about 12,800 statements by US politicians (12,779 after cleaning), each rated on PolitiFact's six-point scale by journalists, with metadata on speaker, venue and topic, and official train, validation and test splits. It is downloaded directly from the authors' GitHub repository and licensed for research use. Because the statements are public claims by public figures, personal-data risk is low. Following common practice, the six labels are collapsed into the triage target *likely false* (pants-fire, false, barely-true), which covers 44% of claims (Figure 2)."));
body.push(...fig("fig_labels.png", "Verdict distribution per split and the binary triage target.", 520));
body.push(p("The Week 3 source audit rated the data green for accuracy (professional labels) but amber for consistency and red for timeliness: the claims carry no dates. Crucially, the audit asked *when each field becomes known*. Two fields fail: the speaker's credit-history counts, which according to the dataset documentation include the claim's own verdict, and the justification, which is extracted from the journalist's ruling. Both are excluded from every deployable model and kept only as deliberate leakage demonstrations. Party affiliation is known but sensitive, so it is excluded and tested separately."));
body.push(h2("2.2  Components and technology"));
body.push(p("The stack is small and open source: `requests` for ingestion; read-only TSV snapshots with SHA-256 hashes and Parquet for storage; pandas and scikit-learn (Pedregosa *et al.*, 2011) for processing and modelling; MLflow with a SQLite backend for experiment tracking (Zaharia *et al.*, 2018); and two serving channels, a Streamlit web application for the desk and a FastAPI REST service for a newsroom content system. Fifteen pytest tests run on every push through GitHub Actions."));

// ---------- 3 Implementation
body.push(h1("3  Implementation"));
body.push(p("The whole process runs with one command, `python -m src.pipeline`, in about five minutes on a laptop (Figure 3)."));
body.push(...fig("fig_flow.png", "Pipeline process flow from download to application.", 380));
body.push(h2("3.1  Validation and cleaning"));
body.push(p("A validation gate stops the pipeline on a wrong column count, fewer than 500 rows or more than 1% unknown labels. The audit found real problems: reading the files without CSV quoting creates about 60 phantom rows; two training rows have no label; and 7 validation and 5 test claims repeat a training claim word for word, so they were removed to keep the test set unseen. Missing job, state and venue values (up to 28%) become an explicit *unknown* category, because a missing field is itself informative."));
body.push(h2("3.2  Leakage-free features"));
body.push(p("Features describe only what is known when a claim arrives: TF-IDF of the statement (word 1–2-grams and character 3–5-grams), topic tags, venue, speaker job and state. All transformers are fitted inside a scikit-learn pipeline on the training split only."));
body.push(p("The speaker's track record needed the most care. Subtracting the claim's own verdict from the dataset's counts looks like a fix but is not: for a speaker seen in training, *which* count was reduced reveals the label. Instead, the track record is rebuilt from training labels only, using out-of-fold counts for training rows, a standard defence for target encoding (Micci-Barreca, 2001) (Figure 4). A unit test flips a training label and asserts that the row's own features do not change (Figure 5)."));
body.push(...fig("code_track_record.png", "Speaker track record built from training labels only (out-of-fold for training rows).", 560));
body.push(...fig("code_test_leakage.png", "Leakage test: a row's own label can never reach its features.", 520));
body.push(h2("3.3  Models and selection"));
body.push(p("Following the Week 3 model plan, models were added in order of complexity: a naive baseline that predicts the base rate (a random queue); a text-only logistic regression; logistic regression on text plus metadata and track record; and gradient boosting on SVD-compressed text plus the same metadata. Three further runs are not deployable: two leakage demonstrations and one fairness ablation that adds party. The regularisation strength C was tuned on the validation split; five-fold cross-validation on the training split measured stability. A more complex model is selected only if it beats a simpler one by at least 0.01 validation PR-AUC. The test split was scored once, after selection, with 95% bootstrap intervals (Efron and Tibshirani, 1993)."));
body.push(h2("3.4  Metrics in business terms"));
body.push(p("The desk cannot check everything, so the primary metric is **precision at capacity**: the share of false claims among the top 20% (Figure 6). PR-AUC is the secondary, threshold-free metric, preferred to accuracy for an outcome that is not balanced (Saito and Rehmsmeier, 2015). Precision converts directly into false claims found per week and into the research time a random process would need to find as many."));
body.push(...fig("code_metrics.png", "Triage metrics: precision, recall and lift at the desk's capacity.", 540));
body.push(h2("3.5  Application"));
body.push(p("The released pipeline and its thresholds are saved with a JSON model card and shared by the app, the API and a command-line scorer, so all three return identical scores. For each claim the app shows a probability, a priority band (*high* = top 20% on validation) and the signals that moved the score, computed as coefficient × feature value of the linear model. The API validates input and returns the same result with an explanation (Figure 7)."));
body.push(...fig("code_api.png", "REST endpoint used by a newsroom content system.", 500));

// ---------- 4 Challenges
body.push(h1("4  Challenges and solutions"));
body.push(...table("Main challenges and how they were solved.", ["Challenge", "Solution"], [
  ["Target leakage in the dataset's credit-history counts; a naive correction still leaked (gradient boosting reached 0.83 PR-AUC).", "Track record rebuilt from training labels with out-of-fold counts; leakage kept as labelled demonstrations; automated test."],
  ["Justification text is written during the fact-check.", "Excluded from deployable models; shown to users only after they guess in the teaching mode."],
  ["No dates, so walk-forward validation is impossible.", "Official splits as in Wang (2017), cross-split duplicates removed, 5-fold CV for stability; stated as a limitation."],
  ["Political fairness: party is reflected indirectly.", "Party excluded from inputs; error rates by party audited; ablation shows adding party widens the gap."],
  ["Parsing and configuration traps: phantom rows; YAML reading 'true'/'false' as booleans.", "Default CSV quoting; quoted labels in the config; validation gate catches both."],
  ["Explanations confusing for users (standardised history features, rare categories).", "Track-record features merged into one readable signal; rare categories labelled 'other'."],
], [4300, 4726]));
body.push(p("The leakage episode shaped the project. In Week 5, gradient boosting appeared to outperform everything else with 0.82 validation PR-AUC, matching the leaky model almost exactly. Treating the agreement as a warning rather than a success revealed the problem; after the fix, the honest score fell to 0.67 and the simpler logistic regression won. This matches the general warning of Kaufman *et al.* (2012) that leakage most often hides in fields recorded after the outcome."));

// ---------- 5 Results
body.push(h1("5  Results"));
body.push(h2("5.1  Model comparison"));
body.push(p("On validation, adding metadata and the track record to text raised PR-AUC from 0.665 to 0.707 (Figure 8). Gradient boosting did not justify its complexity (0.671). The hatched bars show what the leaky variants would have claimed."));
body.push(...fig("fig_model_comparison.png", "Validation PR-AUC of all experiments; hatched bars are not deployable.", 540));
body.push(...table("One-time test results (1,262 claims; 95% bootstrap intervals).", ["Model", "PR-AUC", "ROC-AUC", "False claims in top 20%", "False claims found / week"], [
  ["Random queue (naive)", "0.437", "0.500", "43.7% (base rate)", "21.8"],
  ["Text only, LR (baseline)", "0.608 (0.567–0.651)", "0.673", "64.7%", "32.3"],
  ["Text + metadata, LR (released)", "0.649 (0.607–0.692)", "0.705", "69.8% (63.5–75.0%)", "34.9"],
  ["Text + metadata, gradient boosting", "0.618 (0.576–0.665)", "0.681", "65.1%", "32.5"],
], [2900, 1600, 1000, 1900, 1626], 2));
body.push(p("The released model meets the Week 1 success criterion with margin: 69.8% of its top 20% are false, a lift of 1.6 over random. On the original six-class task it reaches 27.7% accuracy, comparable to the best model in the LIAR paper (27.4%; Wang, 2017). Figure 9 shows the decision view: precision of the queue for any capacity the desk might choose."));
body.push(...fig("fig_capacity_curve.png", "At the desk's capacity, about 7 in 10 queued claims are false, against 4 in 10 at random.", 520));
body.push(h2("5.2  The application"));
body.push(p("Figures 10–12 show the application. The single-claim view gives the probability, priority and reasons. The triage queue ranks a weekly batch or an uploaded CSV and reports, for demonstration data, how many false claims the queue would have caught. The teaching mode lets users guess real claims, then reveals the verdict, the model's guess and the fact-checkers' evidence, addressing the brief's aim of teaching users to judge truthfulness. Scoring one claim with its explanation takes about 0.13 seconds; a weekly batch of 250 takes 0.06 seconds."));
body.push(...fig("screen_app_check.png", "Check a claim: probability, priority and the signals behind the score."));
body.push(...fig("screen_app_queue.png", "Triage queue: the 50 claims to check first this week, with the gain over random selection."));
body.push(...fig("screen_app_learn.png", "Teaching mode: the user guesses, then sees the verdict, the model's guess and the evidence."));
body.push(h2("5.3  Critical evaluation"));
body.push(p("**Overfitting.** Training PR-AUC is 0.85 against 0.71 on validation; the model memorises wording. Cross-validation (0.63 ± 0.02) confirms the estimate is stable but modest. Recall within the top 20% is only 32%, so two in three false claims still fall outside the queue."));
body.push(p("**What the model relies on.** The strongest word signals include function words and politicians' names (Figure 13), so part of what it learns is *who* is being talked about rather than how claims are phrased. Claims with precise numbers are rated false less often in the data (31% vs 48%), and the model reflects this. A bag-of-words model cannot verify facts; it ranks by statistical association."));
body.push(...fig("fig_top_words.png", "Words with the strongest weights in the released model.", 440));
body.push(p("**Fairness.** Party is not an input, yet true claims by Republican speakers are flagged 16% of the time against 6% for Democrats (Figure 14). Base rates in this dataset differ too (46% vs 33% false), partly because PolitiFact selects which claims to check, so the data reflects selection as well as behaviour (Barocas, Hardt and Narayanan, 2023). Adding party as a feature widens the gap (18% vs 4%), which supports excluding it. Because a flag changes only the order of checking and never the verdict, the harm is extra scrutiny, not a false label; the gap is reported with every release and is part of the pilot's stop rule."));
body.push(...fig("fig_fairness.png", "Released model on the test set by speaker's party; party is not a model input.", 560));
body.push(p("**Topics and monitoring.** Health care, immigration and candidate biographies carry the highest share of false claims; economy and education the lowest (Appendix). The drift monitor raised no alert on a normal batch, but did on claims from speakers without a track record (score PSI 0.28; Siddiqi, 2006) and on off-domain technology news (38% unseen words), which are the situations in which the model should not be trusted."));

// ---------- 6 Conclusion
body.push(h1("6  Conclusion and future work"));
body.push(p("ClaimCheck is a complete, reproducible triage system: validated ingestion, leakage-free features, baselines and challengers compared on validation, one honest test, experiment tracking, a web application with explanations and a teaching mode, a REST API, drift and latency checks, and documentation for handover. It met its success criterion: about 70% of the claims it would send to the desk were false, against 44% at random, or about 13 more false claims found per week."));
body.push(p("The verdict is to **pilot**, not deploy. The data is US political claims from 2007–2016 without dates, and the party gap needs real-world monitoring. An eight-week pilot should show the queue next to the desk's own choices, measure false claims debunked per researcher-week, and stop if queue precision falls below 55% for two weeks or the fairness gap widens."));
body.push(p("Future work, in priority order:"));
body.push(bullet("**Current and German-language data:** retrain on recent claims from German fact-checkers to test transfer to a German newsroom."));
body.push(bullet("**Evidence retrieval:** add retrieved evidence available before checking, the direction LIAR-PLUS was built for (Alhindi, Petridis and Muresan, 2018)."));
body.push(bullet("**Transformer models:** fine-tune a multilingual language model, compared against this baseline under the same leakage rules."));
body.push(bullet("**Feedback loop:** record researchers' verdicts on queued claims to re-tune thresholds and measure real precision."));
body.push(bullet("**Human-AI trust study:** use the teaching mode, with ethics approval, to study whether people trust AI or human fact-checkers more (the brief's fourth aim)."));

// ---------- References
body.push(h1("References"));
const refs = [
  "Alhindi, T., Petridis, S. and Muresan, S. (2018) ‘Where is your evidence: improving fact-checking by justification modeling’, *Proceedings of the First Workshop on Fact Extraction and VERification (FEVER)*. Brussels, pp. 85–90.",
  "Barocas, S., Hardt, M. and Narayanan, A. (2023) *Fairness and machine learning: limitations and opportunities*. Cambridge, MA: MIT Press.",
  "Efron, B. and Tibshirani, R.J. (1993) *An introduction to the bootstrap*. New York: Chapman & Hall.",
  "Graves, L. (2016) *Deciding what’s true: the rise of political fact-checking in American journalism*. New York: Columbia University Press.",
  "Hassan, N., Arslan, F., Li, C. and Tremayne, M. (2017) ‘Toward automated fact-checking: detecting check-worthy factual claims by ClaimBuster’, *Proceedings of the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*. Halifax, pp. 1803–1812.",
  "Kaufman, S., Rosset, S., Perlich, C. and Stitelman, O. (2012) ‘Leakage in data mining: formulation, detection, and avoidance’, *ACM Transactions on Knowledge Discovery from Data*, 6(4), article 15.",
  "Micci-Barreca, D. (2001) ‘A preprocessing scheme for high-cardinality categorical attributes in classification and prediction problems’, *ACM SIGKDD Explorations Newsletter*, 3(1), pp. 27–32.",
  "Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B., Spitzer, E., Raji, I.D. and Gebru, T. (2019) ‘Model cards for model reporting’, *Proceedings of the Conference on Fairness, Accountability, and Transparency*. Atlanta, GA, pp. 220–229.",
  "Pedregosa, F. *et al.* (2011) ‘Scikit-learn: machine learning in Python’, *Journal of Machine Learning Research*, 12, pp. 2825–2830.",
  "Saito, T. and Rehmsmeier, M. (2015) ‘The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets’, *PLOS ONE*, 10(3), e0118432.",
  "Siddiqi, N. (2006) *Credit risk scorecards: developing and implementing intelligent credit scoring*. Hoboken, NJ: Wiley.",
  "Vosoughi, S., Roy, D. and Aral, S. (2018) ‘The spread of true and false news online’, *Science*, 359(6380), pp. 1146–1151.",
  "Wang, W.Y. (2017) ‘“Liar, liar pants on fire”: a new benchmark dataset for fake news detection’, *Proceedings of the 55th Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*. Vancouver, pp. 422–426.",
  "Wirth, R. and Hipp, J. (2000) ‘CRISP-DM: towards a standard process model for data mining’, *Proceedings of the 4th International Conference on the Practical Applications of Knowledge Discovery and Data Mining*. Manchester, pp. 29–39.",
  "Zaharia, M. *et al.* (2018) ‘Accelerating the machine learning lifecycle with MLflow’, *IEEE Data Engineering Bulletin*, 41(4), pp. 39–45.",
];
refs.forEach((r) => body.push(new Paragraph({ spacing: { after: 100, line: 264 }, indent: { left: 360, hanging: 360 }, children: runs(r) })));

// ---------- Appendix
body.push(h1("Appendix  Reproduction and additional results"));
body.push(p("Commands: `pip install -r requirements.txt`, `python -m src.pipeline`, `python -m pytest -v`, `streamlit run app/streamlit_app.py`, `uvicorn api.main:app --port 8000`. A step-by-step guide is in `docs/HOW_TO_RUN.md`; week-by-week deliverables are in `weeks/`."));
body.push(...fig("terminal_pytest.png", "All 15 automated tests pass (data rules, leakage, metrics, API).", 560));
body.push(...fig("terminal_api.png", "REST API response for one claim.", 520));
body.push(...fig("fig_subjects.png", "Share of claims rated likely false by topic (training data).", 460));
body.push(...fig("screen_app_insights.png", "Model-insights tab of the application."));

const doc = new Document({
  creator: "<YOUR NAME>", title: "ClaimCheck – M516 project report",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 56, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 30, bold: true, color: "1F3864" }, paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: FONT, size: 24, bold: true, color: "2E5597" }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1300, bottom: 1300, left: 1300, right: 1300 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "ClaimCheck · M516 · page ", size: 16, color: "888888" }), new TextRun({ children: [PageNumber.CURRENT], size: 16, color: "888888" })] })] }) },
    children: body,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync("M516_Project_Report.docx", b); console.log("written"); });

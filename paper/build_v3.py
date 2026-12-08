"""Revised paper (after review) in the IEEE A4 conference template. All numbers come from research/out2."""
import json, os, re, shutil, zipfile
import pandas as pd
from docxlib import *   # template parts and paragraph/table/figure helpers built on the template's own styles

R = '/home/claude/research/out2'
F = json.load(open(f'{R}/paper_facts.json'))
def f2(x): return '{:.2f}'.format(x)
def f3(x): return '{:.3f}'.format(x)
def pct(x): return f'{round(100 * x)}%'

FIGS = {  # rid: (file, width_pt)
    'rIdFig1': ('fig/fig1_600.png', 503.832, 240.169),
    'rIdFig2': ('fig/fig2_sweeps.png', 504.0, 504.0 * 2040 / 4200),
    'rIdFig3': ('fig/fig3_heldout.png', 504.0, 504.0 * 2070 / 4200),
    'rIdFig5': ('fig/fig5_risk.png', 241.2, 241.2 * 1470 / 2010)}
def emu(pt): return int(pt * 12700)
FIGNUM = {'rIdFig1': 1, 'rIdFig2': 2, 'rIdFig5': 3, 'rIdFig3': 4}
def cap(rid, text):
    # template caption style with its list numbering switched off and the label written out, so Word and
    # other renderers agree on numbering across text boxes and body text
    return P('figurecaption', f'Fig. {FIGNUM[rid]}. ' + text, '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>')
def fig_inline(rid, caption, descr):
    _, w, h = FIGS[rid]
    return picture(rid, emu(w), emu(h), rid, descr) + cap(rid, caption)
def fig_wide(rid, caption, descr):
    _, w, h = FIGS[rid]
    return textbox(picture(rid, emu(w), emu(h), rid, descr) + cap(rid, caption), emu(h) + 640000)


# ================================================================ revised body (after review)
TITLE = 'Predicting the Reliability of Knowledge-Graph Retrieval for Industrial Maintenance'
AUTHOR = ('<w:p><w:pPr><w:pStyle w:val="Author"/><w:spacing w:before="100" w:after="40"/><w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr></w:pPr>'
          + runs('Shivaprasad Sankesha Narayana<br/><i>Independent Researcher</i><br/>Houston, Texas, USA<br/>[email address or ORCID]',
                 '<w:sz w:val="18"/><w:szCs w:val="18"/>') + '</w:p>')

G = F  # revised facts
CT, E2, CR, AB, OV = G['counts'], G['e2'], G['e3'], G['abl'], G['e3_overall']
X5, X8, V8, E7, CAL, CUT = G['e5'], G['e8'], G['e8v2'], G['e7'], G['calib'], G['cutoff']
X9, X10, CR2, COV, CN2 = G['e9'], G['e10'], G['calib_rev2'], G['coverage'], G['counts_rev2']
def own2(case, mode, pl, n=50): return CR2[case][f'{mode}|{pl}|n{n}']
C1 = G['cross']
def iv(a, b): return f'{f3(a)} to {f3(b)}'
def own(case, pl, n=50): return CAL[case][f'cal{pl}>{pl}|n{n}']
OWN = [own(c, p)[0] for c in ('ocr|CAR', 'typo|CAR', 'typo|CAR-v2') for p in 'AB'] + [own2(c, 'all', p)[0] for c in ('real|CAR', 'real|Hybrid-R', 'real|CAR-v3') for p in 'AB'] + [own2('ocr|CAR-v3', 'resolver', p)[0] for p in 'AB']
NAIVE = [CAL[c][f'naive|{p}'] for c in ('ocr|CAR', 'typo|CAR-v2') for p in 'AB']
N_TEST = CT['e1_runs'] + CT['e3_runs'] + CT['e5_runs'] + 100 + 100 + 100 + CN2['e9'] + CN2['e10'] + CN2['e11']   # + E7, E8 (frozen), E8 (CAR-v2), E9, E10, E11
OTH8 = [X8[f'{s}|1.0']['wrong_asset'] for s in ('BM25', 'Dense+BM25', 'Hybrid-R')]

ABSTRACT = ('Graph-grounded retrieval can assemble maintenance evidence that similarity search cannot, but in a plant it depends on recognizing the question, identifying the right asset, and trusting a graph that may lag its source systems. '
            'This paper models retrieval as a series system whose complete-evidence rate is the product of component reliabilities, and asks whether that rate can be predicted before deployment. '
            f'Two synthetic plants, five difficulty dials, and three held-out noise families, one learned from real maintenance work orders, were used to compare nine retrieval systems, dense and fused baselines included, over {N_TEST:,} test runs of 200 questions. '
            f'Fitted on development data, the model predicted a rule-based hybrid on {E2["n_configs"]} unseen runs with a mean absolute error of {f3(E2["mae"])} (95% interval {iv(*E2["mae_ci"])}); when component failures were made to coincide, the error grew to {f2(E7["1.0"]["mae"])}. '
            'A confidence-aware router with fuzzy identity resolution, learned intent recognition, abstention, and source repair was perfect on the designed dials, which is read as co-design. '
            f'On real maintenance text it kept {pct(X9["CAR|1.0"]["complete"])} complete evidence with no wrong-asset answers; under optical-character-recognition noise it declined rather than guessed; under keyboard typos it answered few questions, and {pct(COV["E8_typo1"]["CAR"]["sel_wrong"])} of those cited the wrong asset. '
            f'Fifty labeled questions from the same plant predicted every new curve with errors of {f3(min(OWN))} to {f3(max(OWN))}, against up to {f2(max(NAIVE))} without calibration, provided every factor the noise touches is re-measured.')
KEYWORDS = 'abstention, asset management, entity resolution, information retrieval, knowledge graphs, reliability modeling, retrieval-augmented generation'

# ---------------------------------------------------------------- tables
t1 = table([1100, 820, 2940], [
    ('head', [C('Dial'), C('Range'), C('What changes')]),
    ('body', [C('Paraphrase, <i>π</i>', 'start'), C('0 to 1'), C('relationship and multi-hop questions written with held-out templates', 'start')]),
    ('body', [C('Tag noise, <i>ν</i>', 'start'), C('0 to 1'), C('separators and case; class prefix dropped only when the short form stays unique', 'start')]),
    ('body', [C('Ambiguity, <i>α</i>', 'start'), C('0 to 0.4'), C('share of underspecified or nonexistent tags; the correct response is to abstain', 'start')]),
    ('body', [C('Staleness, <i>σ</i>', 'start'), C('0 to 0.6'), C('feeds and hasWorkOrder edges missing from the graph; source records intact', 'start')]),
    ('body', [C('Distractors, <i>δ</i>', 'start'), C('0 to 8'), C('preventive orders per failure that reuse the corrective order’s wording', 'start')]),
    ('body', [C('Coupling, <i>γ</i>', 'start'), C('0 to 1'), C('tag noise, paraphrase, and missing edges fall on the same assets (E7 only)', 'start')]),
    ('body', [C('OCR noise<sup>a</sup>', 'start'), C('0 to 1'), C('character confusions such as 0 read as O and 1 read as l', 'start')]),
    ('body', [C('Typos<sup>a</sup>', 'start'), C('0 to 1'), C('one keyboard error per tag: a dropped, doubled, or swapped character, or a neighboring digit', 'start')]),
    ('body', [C('Real text<sup>a</sup>', 'start'), C('0 to 1'), C('spellings, casing, and identifier styles learned from real maintenance work orders', 'start')]),
])
t1_note = 'Held out: never used in designing, training, or tuning the systems under test.'

tE = table([560, 3040, 1260], [
    ('head', [C('Exp.'), C('Purpose'), C('Runs')]),
    ('body', [C('E1'), C('Sweep each dial alone', 'start'), C('500')]),
    ('body', [C('E2'), C('Predict Hybrid-R with (1)-(4)', 'start'), C('560')]),
    ('body', [C('E3'), C('Random multi-dial configurations', 'start'), C('60')]),
    ('body', [C('E4'), C('Ablate each CAR component', 'start'), C('60')]),
    ('body', [C('E5'), C('Held-out OCR noise', 'start'), C('100')]),
    ('body', [C('E6'), C('Calibrate the model on OCR questions', 'start'), C('100<sup>a</sup>')]),
    ('body', [C('E7'), C('Coupled failures', 'start'), C('100')]),
    ('body', [C('E8'), C('Held-out typos; partial-failure calibration', 'start'), C('200<sup>a</sup>')]),
    ('body', [C('E9'), C('Held-out real maintenance text; calibration', 'start'), C(f"{CN2['e9']}<sup>a</sup>")]),
    ('body', [C('E10'), C('CAR-v3 on OCR, typos, and designed dials', 'start'), C(str(CN2['e10']))]),
    ('body', [C('E11'), C('Coverage and risk-coverage sweeps', 'start'), C(str(CN2['e11']))]),
])
tE_note = ('E1: 2 plants × 25 dial settings × 10 seeds; E2 uses the E1 and E3 runs and E4 the E3 runs; E5 and E7: 2 × 5 levels × 10 seeds, each E7 run with its own 50-question sample; '
           'E8: 100 runs with frozen systems and 100 with CAR-v2 on fresh seeds; E9: 2 × 5 rates × 10 fresh seeds; E10: 100 OCR, 30 typo, and 60 designed-dial runs; E11: 60 BM25-T runs on the E3 configurations and 108 CAR-v3 runs over six cutoffs. Calibration samples of 25, 50, or 100 questions were drawn 300 times from 20 separate runs of 100 questions per plant, so no test run is reused.')

def r3(lab, pl, m, lo=None, hi=None, naive=None, bold=False):
    return ('body', [C(lab, 'start', 1, bold), C(pl), C(f3(m), 'center', 1, bold), C('' if lo is None else f'{f3(lo)}-{f3(hi)}'), C('' if naive is None else f3(naive))])
rows3 = [('head', [C('Setting'), C('Plant'), C('MAE'), C('95% interval<sup>a</sup>'), C('Uncali-<br/>brated')])]
rows3.append(r3(f'Hybrid-R, designed dials ({E2["n_configs"]} runs)', 'A, B', E2['mae'], *E2['mae_ci'], bold=True))
for g in ('0.0', '0.5', '1.0'):
    rows3.append(r3(f'Hybrid-R, coupling <i>\u03b3</i> = {float(g):g}', 'A, B', E7[g]['mae'], *E7[g]['mae_ci']))
for case, lab in [('ocr|CAR', 'CAR, OCR, resolver'), ('typo|CAR-v2', 'CAR-v2, typos, resolver')]:
    for pl in 'AB':
        m, lo, hi = own(case, pl); rows3.append(r3(lab, pl, m, lo, hi, CAL[case][f'naive|{pl}']))
for pl in 'AB':
    m, lo, hi = CAL['typo|CAR-v2'][f'cal{"B" if pl == "A" else "A"}>{pl}|n50']; rows3.append(r3('CAR-v2, typos, other plant', pl, m, lo, hi))
for case, mode, lab in [('ocr|CAR-v3', 'resolver', 'CAR-v3, OCR, resolver'), ('real|CAR', 'resolver', 'CAR, real text, resolver'),
                        ('real|CAR', 'all', 'CAR, real text, all factors'), ('real|Hybrid-R', 'all', 'Hybrid-R, real text, all factors')]:
    for pl in 'AB':
        m, lo, hi = own2(case, mode, pl); rows3.append(r3(lab, pl, m, lo, hi, CR2[case][f'naive|{pl}']))
t3 = table([2150, 480, 600, 1040, 640], rows3, mar=57)
t3_note = ('E2 and E7: bootstrap over runs. Calibration rows: 50 questions from the same plant unless stated; percentiles over 300 samples. '
           'Resolver: only the resolver rates are re-measured; all factors: every factor of (1) is re-measured on the sample.')

rows4 = [('head', [C('System'), C('Plant A'), C('Plant B'), C('Wrong<br/>asset'), C('Lookups<br/>per q.')])]
for s, lab in [('BM25', 'BM25'), ('CharTF', 'CharTF'), ('Dense', 'Dense'), ('Dense+BM25', 'Dense+BM25'), ('BM25-T', 'BM25-T'),
               ('Hybrid-R', 'Hybrid-R'), ('CAR', 'CAR'), ('CAR-noFuzzy', ' without fuzzy resolver'),
               ('CAR-noLearned', ' without learned intent'), ('CAR-noAbstain', ' without abstention'), ('CAR-noRepair', ' without source repair')]:
    b = s == 'CAR'
    rows4.append(('body', [C(lab, 'start', 1, b), C(f2(AB[f'{s}|A']['complete']), 'center', 1, b), C(f2(AB[f'{s}|B']['complete']), 'center', 1, b),
                           C(f2(OV[s]['wrong_asset']), 'center', 1, b), C(f2(OV[s]['lookups']), 'center', 1, b)]))
t4 = table([1900, 720, 720, 760, 760], rows4, mar=57)
t4_note = 'Plant columns give the complete-evidence rate; wrong asset is the share of questions answered with evidence for another asset or answered when abstention was correct. Means over 30 configurations per plant, 200 questions each; TF-IDF and TF-IDF+EF are in the release.'

def cv(k, sname, m): return f2(COV[k][sname][m]) if sname in COV[k] else ''
rows5 = [('head', [C(''), C('Designed dials (E3)', 'center', 4), C('Real text, rate 1 (E9)', 'center', 3)]),
         ('head', [C('System'), C('Cov.'), C('Acc.'), C('Wrong'), C('Abst.'), C('Cov.'), C('Acc.'), C('Wrong')])]
for sname in ['BM25', 'Dense+BM25', 'BM25-T', 'Hybrid-R', 'CAR', 'CAR-v3']:
    k3 = 'E3_v3' if sname == 'CAR-v3' else 'E3'; b = sname == 'CAR'
    rows5.append(('body', [C(sname, 'start', 1, b)] + [C(cv(k3, sname, m), 'center', 1, b) for m in ('coverage', 'sel_accuracy', 'sel_wrong', 'correct_abstention')]
                  + [C(cv('E9_real1', sname, m), 'center', 1, b) for m in ('coverage', 'sel_accuracy', 'sel_wrong')]))
t5 = table([1120, 500, 500, 620, 500, 500, 500, 620], rows5, mar=40)
t5_note = 'Cov.: share of answerable questions answered. Acc.: complete evidence among answered. Wrong: wrong asset among answered. Abst.: share of ambiguous or absent tags declined (none occur in E9).'

# ---------------------------------------------------------------- body
content = []; add = content.append
add(P('Abstract', '<i>Abstract</i>: ' + ABSTRACT))
add(P('Keywords', 'Keywords: ' + KEYWORDS))

add(h1('Introduction'))
add(body('A maintenance engineer who asks whether a pump exceeded its vibration limit before a seal failed needs four records that live in four systems: the sensor configuration, a historian reading, the failure event, and the corrective work order. Retrieval-augmented generation (RAG) fetches passages that resemble the question ⟦lewis⟧, and resemblance cannot tell a corrective order from the preventive orders that reuse its wording. Knowledge graphs make these links explicit, and graph-based retrieval has become an active area ⟦edge,peng,pan⟧, including several maintenance applications ⟦ludwig,zhang1,zhang2,keo⟧.'))
add(body('A graph path, however, works only if several things go right at once. The system has to recognize what kind of question it was asked, identify which asset the question names, find every edge the path needs, and assemble the evidence those edges point to. In a plant, each of these can fail: engineers paraphrase, tags are typed inconsistently, duty and standby pumps share descriptions, and graphs drift out of step with the maintenance system. A practitioner therefore needs to know which of these conditions matter and whether reliability can be estimated before go-live.'))
add(body('This paper treats graph-grounded retrieval as a series system and asks two questions. When do knowledge graphs help retrieval for industrial maintenance questions? And can a system’s end-to-end reliability be predicted from measurements of its parts? The contributions are as follows.'))
add(bullet(f'A reliability model that writes the complete-evidence rate as a product of component reliabilities. Fitted on development data, it predicts a rule-based hybrid on {E2["n_configs"]} unseen runs with a mean absolute error (MAE) of {f3(E2["mae"])}, and a stress test shows how far the error grows when its independence assumption is broken.'))
add(bullet('A stress benchmark built from two synthetic plants with different tag conventions, five difficulty dials, a coupling dial, and three held-out noise families that no system was designed for, one of them learned from real maintenance work orders.'))
add(bullet('A confidence-aware router (CAR) that combines fuzzy identity resolution, a learned intent classifier, abstention, and source repair, with ablations, comparisons against lexical, dense, and fused baselines, and coverage and risk-coverage results that separate answering correctly from declining correctly.'))
add(bullet('Evidence that a 50-question calibration sample from the same plant predicts reliability on unseen noise, whether the resolver fails completely, partly, or hardly at all, provided every factor the noise touches is re-measured.'))

add(h1('Related Work'))
add(body('RAG pairs a generator with retrieved passages ⟦lewis⟧, usually ranked by lexical scores such as BM25 ⟦bm25⟧, dense embeddings ⟦dpr⟧, or a fusion of the two ⟦rrf⟧. GraphRAG summarizes an entity graph built from a corpus ⟦edge⟧, a survey organizes graph-based retrieval into indexing, retrieval, and generation stages ⟦peng⟧, and Pan <i>et al.</i> set out a roadmap for combining language models with knowledge graphs ⟦pan⟧. HybridRAG combines vector and graph retrieval and reports gains over either alone ⟦hybridrag⟧.'))
add(body('In maintenance, graph-grounded assistants have been built for voice-driven maintenance ⟦ludwig⟧, maintenance chatbots and equipment maintenance ⟦zhang1,zhang2⟧, aviation maintenance records ⟦keo⟧, and asset operations ⟦mandarapu⟧; ChatP&ID compares retrieval strategies over P&ID graphs ⟦chatpid⟧, and GraphRAG has been applied to oil and gas integrity standards and reservoir engineering ⟦wang,jiang⟧. These studies evaluate pipelines against baselines. This paper adds a model that explains and predicts when such pipelines succeed.'))
add(body('Adaptive retrieval routes questions by estimated complexity ⟦adaptive⟧, and Self-RAG decides when to retrieve and critiques its own output ⟦selfrag⟧. CAR routes by the confidence of identity resolution and intent recognition instead. Its abstention policy follows selective classification, where a model may decline in order to keep the risk of the answers it does give low ⟦geifman⟧. Identity resolution draws on record linkage ⟦fellegi⟧, entity linking ⟦wu⟧, and approximate string matching ⟦navarro⟧. The reliability model borrows the series-system logic of reliability block diagrams ⟦iec61078⟧, familiar to process-industry engineers, and the asset vocabulary follows ISO 14224 ⟦iso14224⟧.'))

add(h1('A Reliability Model for Graph-Grounded Retrieval'))
add(body('A graph-grounded retriever answers a question of family <i>f</i> (direct lookup, entity, relationship, or multi-hop) in four steps. It resolves the asset mention, recognizes the intent, follows the typed edges the intent requires, and returns the records those edges reach. Evidence is <i>complete</i> when the resolved asset is correct and every gold record is returned. Treating the steps as a series system gives, for each family,'))
add(equation('<i>P</i><sub><i>f</i></sub> = <i>r</i><sub><i>f</i></sub> [<i>q</i><sub><i>f</i></sub> (<i>E</i><sub><i>f</i></sub> <i>c</i><sub><i>f</i></sub> + (1 − <i>E</i><sub><i>f</i></sub>) <i>ρ</i><sub><i>f</i></sub>) + (1 − <i>q</i><sub><i>f</i></sub>) <i>κ</i><sub><i>f</i></sub>] + <i>u</i><sub><i>f</i></sub> <i>φ</i><sub><i>f</i></sub>', 1))
add(P('BodyText', 'where <i>r</i><sub><i>f</i></sub> is the probability that the resolver picks the right asset, <i>q</i><sub><i>f</i></sub> the probability that the question’s intent is recognized given a correct asset, <i>E</i><sub><i>f</i></sub> the probability that every required edge is present, <i>c</i><sub><i>f</i></sub> the coverage of a correct path, <i>ρ</i><sub><i>f</i></sub> the success rate when an edge is missing (zero unless the system can repair it), <i>κ</i><sub><i>f</i></sub> the success rate after a wrong intent, <i>u</i><sub><i>f</i></sub> the probability that no asset resolves, and <i>φ</i><sub><i>f</i></sub> the success rate of the fallback in that case. A wrong asset contributes nothing. Each component depends on one dial. With graph staleness <i>σ</i> and <i>m</i><sub><i>f</i></sub> required edges,', '<w:ind w:firstLine="0"/>'))
add(equation('<i>E</i><sub><i>f</i></sub>(<i>σ</i>) = (1 − <i>σ</i>)<sup><i>m</i><sub><i>f</i></sub></sup>', 2))
add(P('BodyText', 'where <i>m</i><sub><i>f</i></sub> = 0 for direct and entity questions, which need no edge, and <i>m</i><sub><i>f</i></sub> = 1 for relationship questions (one feeds edge) and multi-hop questions (one hasWorkOrder edge; the sensor and failure links are attributes of the asset). The resolver and intent terms mix clean and perturbed rates in proportion to the tag-noise rate <i>ν</i> and paraphrase rate <i>π</i>:', '<w:ind w:firstLine="0"/>'))
add(equation('<i>r</i><sub><i>f</i></sub>(<i>ν</i>) = (1 − <i>νη</i><sub><i>f</i></sub>) <i>r</i><sub><i>f</i></sub><sup>clean</sup> + <i>νη</i><sub><i>f</i></sub> <i>r</i><sub><i>f</i></sub><sup>noisy</sup>', 3))
add(P('BodyText', 'where <i>η</i><sub><i>f</i></sub> is the share of mentions in family <i>f</i> that the noise process can perturb. The terms <i>u</i><sub><i>f</i></sub> and <i>φ</i><sub><i>f</i></sub> mix the same way, and <i>q</i><sub><i>f</i></sub>(<i>π</i>) = (1 − <i>π</i>) <i>q</i><sub><i>f</i></sub><sup>canon</sup> + <i>πq</i><sub><i>f</i></sub><sup>para</sup> for relationship and multi-hop questions. With an ambiguous-or-absent share <i>α</i> and abstention rates <i>a</i><sub>amb</sub> and <i>a</i><sub>abs</sub>, the expected complete-evidence rate is', '<w:ind w:firstLine="0"/>'))
add(equation('<i>P</i> = ¼ (1 − <i>α</i>) <sym:F0E5><sub><i>f</i></sub> <i>P</i><sub><i>f</i></sub> + ½ <i>α</i> (<i>a</i><sub>amb</sub> + <i>a</i><sub>abs</sub>).', 4))
add(P('BodyText', 'Every component can be measured on a small labeled sample, so the model turns component tests into an estimate of end-to-end reliability. Multiplying the factors assumes that the conditions behind them strike questions independently. The benchmark’s generator perturbs each condition independently by default, which favors the model; experiment E7 breaks that assumption on purpose.', '<w:ind w:firstLine="0"/>'))

add(h1('Confidence-Aware Routing'))
add(body('CAR raises each factor in (1) or converts its failures into safe ones. Fig. 1 shows where it sits in a reference architecture.'))
add(h2('Fuzzy Identity Resolution'))
add(with_float('The resolver extracts tag-like spans from the question, normalizes them by removing separators and case, and looks them up in a key table holding each asset’s full tag, aliases, local tag without its unit prefix, base tag without its duty or standby suffix, and short form without its class prefix. A short form enters the table only if it names exactly one asset. A span that matches no key exactly is compared with every key by the normalized Indel similarity of RapidFuzz ⟦rapidfuzz⟧, 100(1 − <i>d</i>/(|<i>a</i>| + |<i>b</i>|)), where <i>d</i> counts the insertions and deletions that turn one string into the other ⟦navarro⟧. The best key is accepted if it scores at least 90. The cutoff was fixed before testing: at 90, one dropped or doubled character is tolerated in keys of six or more characters, but a substituted character, which costs two edits, only in keys of ten or more, so a single wrong digit in a short tag is never silently repaired. On development seeds, cutoffs of 80 and 85 produced wrong-asset answers for {pct(CUT["80"]["wrong_asset"])} and {pct(CUT["85"]["wrong_asset"])} of questions, while 90, 95, and 100 produced none. Candidates are then scored on context: four points for a full-tag match, three for a unique short form, one for an alias, and two each when the question names the asset’s process system, its duty or standby role, or its unit. The resolver reports a single winner as resolved, a tie as ambiguous, and no candidate as unresolved.'.replace('{pct(CUT["80"]["wrong_asset"])}', pct(CUT['80']['wrong_asset'])).replace('{pct(CUT["85"]["wrong_asset"])}', pct(CUT['85']['wrong_asset'])),
               fig_wide('rIdFig1', 'Reference architecture. CAR resolves identity, routes by learned intent, repairs missing graph edges from the source record, and abstains when identity is ambiguous or unresolved. Solid outlines: implemented and evaluated here; dashed outlines: deployment components not evaluated.',
                        'Reference architecture with source systems, semantic layer, query-time retrieval, and grounded answer lanes')))
add(h2('Learned Intent Recognition'))
add(body('A logistic-regression classifier over word and character n-grams ⟦sklearn⟧ predicts the question family after numbers and identifiers are masked. It is trained only on Plant A questions from a training seed, using canonical templates and a training paraphrase pool that shares no template with the test pool. A question containing a failure-event identifier is treated as a direct lookup. On paraphrased test questions the classifier recognized 83% (Plant A) and 84% (Plant B) of relationship questions and all multi-hop questions; the keyword rules of the rule hybrid recognized none. When the classifier’s confidence is below a threshold <i>θ</i>, CAR also follows the path for the second most likely intent.'))
add(h2('Abstention and Source Repair'))
add(body('CAR abstains whenever identity is ambiguous or unresolved; in a deployment, the response would list the candidate assets and ask for the unit, system, or role. When a typed path finds that a required edge is missing from the graph, CAR reads the relationship from the authoritative source record by key: the downstream asset from the asset register, or the corrective order from the maintenance system, where it references the failure notification. Each repair counts as one source lookup. Remaining result slots are filled with BM25 restricted to records of the resolved asset. The system is read-only and supports decisions; maintenance authorization and management of change stay with qualified engineers.'))

add(h1('Experimental Design'))
add(h2('Plants'))
add(body('Plant A is a crude distillation unit with 40 assets (ten pumps in five duty and standby pairs, ten heat exchangers, eight vessels, and twelve control valves) tagged in the form P-101A. Plant B adds a hydrotreater, giving 80 assets with unit-prefixed tags such as 100-P-101A. Local tags repeat across Plant B’s units, so a tag without its unit is genuinely ambiguous there, which is not the case in Plant A. Each asset has sensors, a peak historian reading per sensor, three failure events with class-specific modes, one corrective work order per failure that references it, a configurable number of preventive orders with the same wording, and two documents. The evidence corpus holds 700 records for Plant A and 1,400 for Plant B at the default distractor density.'))
add(h2('Questions and Difficulty Dials'))
add(body('A run is one plant, one setting of the dials, and one seed, with 200 questions spread evenly over direct, entity, relationship, and multi-hop families, plus an ambiguous-or-absent share whose gold response is abstention. Table I lists the dials. Paraphrases at test time come from a pool disjoint from the classifier’s training pool. The coupling dial <i>γ</i> gives each asset a latent score; with probability <i>γ</i>, the draws that decide whether a question’s tag is noisy, whether it is paraphrased, and whether its edge is missing all use that score instead of independent draws, so the three failures land on the same assets. The three noise families in Table I were added after the systems under test were frozen, in this order: OCR confusions, keyboard typos, and real maintenance text. The real-text family is learned from the training split of MaintNorm ⟦maintnorm⟧, 9,600 work-order texts from three Australian mining and mineral-processing companies in which each raw token is paired with its normalized form. Each word of a question is replaced by one of its observed raw spellings at the corpus rate for that word (temperature becomes temp, bearing becomes brg, and becomes &), the tag is written in the corpus identifier style without separators, and the whole question takes a corpus casing style (31% upper case, 20% lower case).'))
add(tablehead('Difficulty Dials')); add(t1); add(tablefoot(t1_note, 4))
add(tablehead('Experiments')); add(tE); add(tablefoot(tE_note, 8))
add(h2('Systems'))
add(body('Nine fixed systems and CAR are compared. BM25 ⟦bm25⟧, TF-IDF, and a character n-gram TF-IDF (CharTF), which is robust to messy identifiers, are the lexical baselines. Dense ranks records by the cosine similarity of WordLlama embeddings ⟦wordllama⟧ (256 dimensions), a pretrained general-purpose text-embedding model built from the token embeddings of large language models, and Dense+BM25 fuses the dense and BM25 rankings by reciprocal rank fusion ⟦rrf⟧ with <i>k</i> = 60, the usual hybrid search of production RAG systems. Contextual sentence encoders ⟦dpr⟧ could not be downloaded in the offline experimental environment; the release includes a script that adds one. BM25-T abstains when the top BM25 score falls below a threshold. TF-IDF+EF restricts TF-IDF to the asset chosen by a rule-based resolver. Hybrid-R is a rule-based graph hybrid with exact tag matching and keyword intent rules; it abstains on ties and otherwise falls back to TF-IDF. CAR is the router of Section IV, and four ablations each remove one of its components. Two later versions are reported separately and never in place of CAR. CAR-v2 corrects a span-extraction rule exposed by the typo test (Section VI-D). CAR-v3 adds OCR-aware normalization: inside a token that already holds a digit, characters that OCR confuses with digits (O, l, S, B, and others) are read as those digits, except a final A or B after three digits, which is a duty or standby suffix. CAR-v3 was designed on development seeds after the OCR results and frozen, with CAR-v2, before the real-text family was built. All systems return at most five records and none reads gold labels or question families.'))
add(h2('Protocol'))
add(body('Seeds are separated by purpose. The intent classifier was trained on a Plant A training seed. The confidence threshold (<i>θ</i> = 0.9) and the BM25-T threshold (8) were tuned on Plant A development seeds, and the model’s component rates were measured on development seeds for each plant. Table II lists the eight experiments; all use test seeds that played no part in tuning. The primary metric is the complete-evidence rate. The wrong-asset rate counts answers that cite another asset, or that answer when abstention was correct. Per configuration, CAR and the best fixed system are compared with an exact McNemar test ⟦mcnemar⟧. Intervals on MAE are 2.5th to 97.5th percentiles of 4,000 bootstrap resamples of the runs ⟦efron⟧. To separate answering correctly from declining correctly, coverage is the share of answerable questions a system answers, selective accuracy the complete-evidence rate among answered questions, selective risk the wrong-asset rate among them, and correct abstention the share of ambiguous or absent tags declined ⟦geifman⟧; risk-coverage curves trace selective risk as a confidence threshold varies.'))

add(h1('Results'))
add(body('Fig. 2 shows each system as one dial moves.'))
add(h2('Where Typed Relationships Help'))
cl = G['clean']; bestA = max(cl['A'][s] for s in ('BM25', 'TF-IDF', 'CharTF', 'Dense', 'Dense+BM25')); bestB = max(cl['B'][s] for s in ('BM25', 'TF-IDF', 'CharTF', 'Dense', 'Dense+BM25'))
CF = G['clean_fam']
add(body(f'On clean input, Hybrid-R returned complete evidence for {f2(cl["A"]["Hybrid-R"])} of questions in Plant A and {f2(cl["B"]["Hybrid-R"])} in Plant B, against {f2(bestA)} and {f2(bestB)} for the best similarity baseline (Dense+BM25 in Plant A, CharTF in Plant B). The gap sits in the structured families: no similarity system assembled complete evidence for any clean multi-hop question, because none could separate a corrective order from preventive orders with the same wording. Dense retrieval did not close the gap. On its own it recognized entities well ({f2(CF["Dense"]["entity"])}) but found the right failure event for only {f2(CF["Dense"]["direct"])} of direct lookups, because an identifier such as F-132 carries no meaning in an embedding. The lead of the graph narrowed as dials rose but crossed over only at extremes: at a paraphrase rate of {f2(C1["A:pi"]["crossover"])} (Plant A) and {f2(C1["B:pi"]["crossover"])} (Plant B), and at a tag-noise rate of about {f2(C1["B:nu"]["crossover"])} in Plant B only. At 60% staleness the hybrid still led by {f2(C1["A:sigma"]["gap_at_max"])} (Plant A) and {f2(C1["B:sigma"]["gap_at_max"])} (Plant B).'))
add(h2('The Model Predicts the Rule Hybrid'))
add(body(f'Fitted on development seeds and applied to all {E2["n_configs"]} E1 and E3 test runs, the model predicted Hybrid-R’s complete-evidence rate with an MAE of {f3(E2["mae"])} (95% interval {iv(*E2["mae_ci"])}; {iv(*E2["mae_ci_seedblock"])} when whole seeds are resampled), a coefficient of determination of {f2(E2["r2"])}, and a largest error of {f3(E2["max_abs_err"])} (Table III). The MAE of single seeds ranged from {f3(E2["mae_per_seed_range"][0])} to {f3(E2["mae_per_seed_range"][1])}. Predictions ran slightly low (bias {f3(E2["bias"])}) because the TF-IDF fallback sometimes recovered evidence. CAR sat at the ceiling, so its fit carries no information.'))
add(h2('Router Performance on the Designed Dials'))
add(body(f'Across the 60 random configurations, CAR returned complete evidence for every question and never cited the wrong asset (Table IV). The best fixed system, chosen per configuration with hindsight from all nine, averaged {f2(CR["by_plant"]["A"]["best"])} (Plant A) and {f2(CR["by_plant"]["B"]["best"])} (Plant B), with wrong-asset rates of {f2(CR["by_plant"]["A"]["best_wrong"])} and {f2(CR["by_plant"]["B"]["best_wrong"])}. CAR’s advantage was significant in every configuration (exact McNemar <i>p</i> ≤ 3.1 × 10<sup>−5</sup>). The best fixed system was Hybrid-R in {CR["best_fixed_counts"]["Hybrid-R"]} configurations, BM25-T in {CR["best_fixed_counts"]["BM25-T"]}, and CharTF in {CR["best_fixed_counts"].get("CharTF", 0)}; neither dense system was best in any. Repair cost {f2(OV["CAR"]["lookups"])} source lookups per question.'))
add(tablehead('Accuracy of the Reliability Model')); add(t3); add(tablefoot(t3_note, 9))
add(tablehead('Results on 60 Random Configurations')); add(t4); add(tablefoot(t4_note, 10))
add(with_float(f'Every component mattered. Removing the fuzzy resolver, which removes the normalized key table as well as the edit-similarity step, cut complete evidence to {f2(AB["CAR-noFuzzy|A"]["complete"])} and {f2(AB["CAR-noFuzzy|B"]["complete"])}; removing the learned intent classifier, to {f2(AB["CAR-noLearned|A"]["complete"])} and {f2(AB["CAR-noLearned|B"]["complete"])}; and removing source repair, to {f2(AB["CAR-noRepair|A"]["complete"])} and {f2(AB["CAR-noRepair|B"]["complete"])}. Removing abstention cut complete evidence to {f2(AB["CAR-noAbstain|A"]["complete"])} and {f2(AB["CAR-noAbstain|B"]["complete"])} and raised the wrong-asset rate from zero to {f2(OV["CAR-noAbstain"]["wrong_asset"])}. These perfect scores should be read with care: the noise generator and the resolver were designed together, so the designed dials measure co-design, not generalization.',
               fig_wide('rIdFig2', 'Complete-evidence rate as one dial varies with the others at zero; Plant A top, Plant B bottom; means over ten seeds of 200 questions. Similarity baselines, dense ones included, stay near 0.5 because they cannot assemble multi-record evidence.',
                        'Ten line charts of complete-evidence rate against five difficulty dials for seven systems in two plants')))
add(h2('Answering Versus Declining'))
cE = COV['E3']; BT = G['coverage']['bm25t_at']; RCP = G['coverage']['risk_coverage_car_pooled']
add(body(f'Table V splits the complete-evidence rate into coverage and selective accuracy. On the designed dials the similarity systems answered every answerable question and assembled complete evidence for {f2(cE["BM25"]["sel_accuracy"])} to {f2(cE["Dense+BM25"]["sel_accuracy"])} of them; BM25 cited the wrong asset in {f2(cE["BM25"]["sel_wrong"])} of its answers. BM25-T bought accuracy by declining: it answered {f2(cE["BM25-T"]["coverage"])} of answerable questions with a selective accuracy of {f2(cE["BM25-T"]["sel_accuracy"])} and declined {f2(cE["BM25-T"]["correct_abstention"])} of unanswerable ones. CAR’s perfect score is the sum of answering every answerable question correctly and declining every unanswerable one. Fig. 3 shows the trade-off as a threshold moves. Sweeping BM25-T’s score threshold lowered its selective risk from {f2(BT["1.0"]["sel_wrong"])} at full coverage to {f2(BT["0.5"]["sel_wrong"])} at half coverage. Sweeping CAR-v3’s fuzzy cutoff on the three held-out families at rate 0.5 moved it from a coverage of {f2(RCP["70.0"]["coverage"])} with a risk of {f3(RCP["70.0"]["sel_wrong"])} (cutoff 70) to {f2(RCP["90.0"]["coverage"])} with {f3(RCP["90.0"]["sel_wrong"])} (cutoff 90) and {f2(RCP["100.0"]["coverage"])} with {f3(RCP["100.0"]["sel_wrong"])} (cutoff 100).'))
add(tablehead('Coverage and Selective Accuracy')); add(t5); add(tablefoot(t5_note, 11))
add(P('Normal', '', '<w:spacing w:before="0" w:after="0"/>'))
add(fig_inline('rIdFig5', 'Risk against coverage. BM25-T as its score threshold varies on the 60 designed-dial configurations; CAR-v3 as its fuzzy cutoff varies on held-out noise at rate 0.5 (labels give the cutoff); single points for systems without a threshold.',
               'Risk-coverage plot of wrong-asset rate among answered questions against coverage'))
add(h2('Held-Out Noise'))
add(body(f'OCR confusions, such as P-1O1A for P-101A, reversed the picture (Fig. 4, top). At an OCR rate of 0.5, CAR returned complete evidence for {f2(X5["CAR|0.5"]["complete"])} of questions against {f2(X5["Hybrid-R|0.5"]["complete"])} for Hybrid-R; at 1.0 it fell to {f2(X5["CAR|1.0"]["complete"])}, below Hybrid-R ({f2(X5["Hybrid-R|1.0"]["complete"])}) and Dense+BM25 ({f2(X5["Dense+BM25|1.0"]["complete"])}). Its wrong-asset rate, however, stayed at zero, while BM25, Dense+BM25, and Hybrid-R reached {f2(X5["BM25|1.0"]["wrong_asset"])}, {f2(X5["Dense+BM25|1.0"]["wrong_asset"])}, and {f2(X5["Hybrid-R|1.0"]["wrong_asset"])}: every OCR substitution cost two edits and fell below the cutoff, so CAR declined rather than guessed. CAR-v3’s normalization, added after this result, raised complete evidence at an OCR rate of 1.0 from {f2(X10["ocr|CAR|1.0"]["complete"])} to {f2(X10["ocr|CAR-v3|1.0"]["complete"])} on fresh seeds, still with no wrong-asset answers, and left the designed dials unchanged.'))
add(body(f'Keyboard typos gave a less comfortable result (Fig. 4, center). At a typo rate of 1.0, CAR returned complete evidence for {f2(X8["CAR|1.0"]["complete"])} of questions and evidence for the wrong asset for {f3(X8["CAR|1.0"]["wrong_asset"])}, against {f2(X8["BM25|1.0"]["wrong_asset"])} for BM25, {f2(X8["Dense+BM25|1.0"]["wrong_asset"])} for Dense+BM25, and {f2(X8["Hybrid-R|1.0"]["wrong_asset"])} for Hybrid-R. A neighboring-digit typo often turns one valid tag into another (100-P-101B into 100-P-102B), which no resolver can detect from the tag alone, so CAR fails safe on unreadable tags but not on plausible ones. The test also exposed a defect: the span extractor absorbed short words such as “by” into a tag span, which sank the edit similarity of otherwise recoverable tags. Fixing that rule (CAR-v2) and rerunning on fresh seeds raised complete evidence at a typo rate of 1.0 to {f2(V8["CAR-v2|1.0"]["complete"])}, with a wrong-asset rate of {f2(V8["CAR-v2|1.0"]["wrong_asset"])}; results on the designed dials and on OCR noise did not change. CAR-v2 is no longer held out with respect to typos, so it is used below only to test calibration. The coverage split shows why the overall rate understates the risk: at a typo rate of 1.0, CAR answered only {pct(COV["E8_typo1"]["CAR"]["coverage"])} of questions, and {pct(COV["E8_typo1"]["CAR"]["sel_wrong"])} of those answers cited the wrong asset.'))
x9 = lambda sname, m='complete': X9[f'{sname}|1.0'][m]
add(with_float(f'Real maintenance text, the third family, hurt every system less than the synthetic families, because most real variants change wording rather than identifiers (Fig. 4, right). At a rate of 1.0, CAR returned complete evidence for {f2(x9("CAR"))} of questions and never cited the wrong asset; Hybrid-R reached {f2(x9("Hybrid-R"))}, with wrong-asset answers for {f3(x9("Hybrid-R", "wrong_asset"))}; the similarity systems stayed between {f2(x9("BM25"))} and {f2(x9("CharTF"))}, and Dense+BM25 cited the wrong asset for {f2(x9("Dense+BM25", "wrong_asset"))}. CAR\u2019s losses came from wording, not identity: abbreviated failure modes and sensor names such as brg degradation and temp broke the typed path\u2019s keyword matching on multi-hop questions. CAR-v3 did worse than CAR here ({f2(x9("CAR-v3"))}), because its normalization read the letters of class words fused to a number, as in vessel208, as digits. The real-text family thus exposed a weakness of the fix designed for OCR, which is what a held-out test is for.',
               fig_wide('rIdFig3', 'Three held-out noise families, both plants pooled (ten seeds each). Top: complete evidence; bottom: wrong-asset answers. CAR-v2 and CAR-v3 are later versions evaluated on fresh seeds (Section V-C).',
                        'Six line charts of complete evidence and wrong-asset rate against noise rate for OCR, typo, and real-text noise')))
add(h2('Calibration Predicts the New Curves'))
oc, ty = CAL['ocr|CAR']['rates'], CAL['typo|CAR-v2']['rates']
add(body(f'For calibration, a sample of 25, 50, or 100 questions with the new noise was drawn from separate runs of one plant, the resolver rates <i>r</i> and <i>u</i> were measured on it, every other component was left at its development value, and the model predicted every test run; each draw was repeated 300 times (Table III). Under OCR noise CAR resolved almost no damaged tags (<i>r</i> = {f3(oc["A"]["r"])} in Plant A and {f3(oc["B"]["r"])} in Plant B), and 50 own-plant questions predicted its curves with a median MAE of {f3(own("ocr|CAR", "A")[0])} and {f3(own("ocr|CAR", "B")[0])}, against {f2(CAL["ocr|CAR"]["naive|A"])} and {f2(CAL["ocr|CAR"]["naive|B"])} without calibration. Under typos CAR-v2 resolved {pct(ty["A"]["r"])} of damaged tags correctly in Plant A and {pct(ty["B"]["r"])} in Plant B, left {pct(ty["A"]["u"])} and {pct(ty["B"]["u"])} unresolved, and resolved the rest to the wrong asset or a tie. This partial case was harder, but 50 own-plant questions still predicted the curves with a median MAE of {f3(own("typo|CAR-v2", "A")[0])} (Plant A) and {f3(own("typo|CAR-v2", "B")[0])} (Plant B), against {f2(CAL["typo|CAR-v2"]["naive|A"])} and {f2(CAL["typo|CAR-v2"]["naive|B"])} without calibration; 25 questions widened the spread (97.5th percentile {f3(own("typo|CAR-v2", "B", 25)[2])} in Plant B) and 100 narrowed it. A sample from the other plant did not transfer: because the two tag conventions fail differently, it gave errors of {f3(CAL["typo|CAR-v2"]["calB>A|n50"][0])} and {f3(CAL["typo|CAR-v2"]["calA>B|n50"][0])}. Real maintenance text was the opposite case. CAR’s resolver read {pct(CR2["real|CAR"]["rates"]["A"]["r"])} and {pct(CR2["real|CAR"]["rates"]["B"]["r"])} of tags correctly, so the damage lay in intent and path coverage, which resolver-only calibration cannot see (median MAE {f3(own2("real|CAR", "resolver", "A")[0])} and {f3(own2("real|CAR", "resolver", "B")[0])}, no better than without calibration). Re-measuring every factor of (1) on the same 50 questions cut the error to {f3(own2("real|CAR", "all", "A")[0])} and {f3(own2("real|CAR", "all", "B")[0])}, and for Hybrid-R from {f3(CR2["real|Hybrid-R"]["naive|A"])} and {f3(CR2["real|Hybrid-R"]["naive|B"])} without calibration to {f3(own2("real|Hybrid-R", "all", "A")[0])} and {f3(own2("real|Hybrid-R", "all", "B")[0])}. For CAR-v3 under OCR noise, whose resolver now read {pct(CR2["ocr|CAR-v3"]["rates"]["A"]["r"])} and {pct(CR2["ocr|CAR-v3"]["rates"]["B"]["r"])} of damaged tags, resolver-only calibration gave {f3(own2("ocr|CAR-v3", "resolver", "A")[0])} and {f3(own2("ocr|CAR-v3", "resolver", "B")[0])}.'))
add(h2('Coupled Failures'))
lk = G['e7_link']['1.0']
add(body(f'E7 tested the independence assumption directly. Runs drew paraphrase and tag-noise rates from 0.2 to 0.8 and staleness from 0.1 to 0.5 (<i>α</i> = 0.1); the model kept its E2 development rates. With independent draws (<i>γ</i> = 0) the MAE was {f3(E7["0.0"]["mae"])}. As coupling rose to 0.5 and 1.0, the MAE grew to {f3(E7["0.5"]["mae"])} and {f3(E7["1.0"]["mae"])} (largest error {f3(E7["1.0"]["max_err"])}); at full coupling, {pct(lk["p_para_given_noisy"])} of questions with a noisy tag were also paraphrased, against {pct(lk["p_para_given_clean"])} of the rest. Almost all of the error was bias in one direction: when failures pile onto the same questions, more questions escape all of them, and the product underestimates reliability (bias {f3(E7["1.0"]["bias"])} at <i>γ</i> = 1). A binomial test of the 50-question calibration sample against the prediction flagged the discrepancy in {pct(E7["1.0"]["flag_rate_50q"])} of runs at full coupling and {pct(E7["0.5"]["flag_rate_50q"])} at 0.5, so 50 questions are too few to detect moderate coupling.'))

add(h1('Discussion'))
add(body('The series-system view gives practitioners a procedure they already know from equipment reliability. Before deploying at a new site or on a new data source, label a small sample of representative questions from that site, measure each component, and multiply. The sample must come from the site itself, because another plant’s sample did not transfer, and every factor the noise can touch must be re-measured, because real text damaged wording, not identifiers. Coverage and selective risk should be reported alongside complete evidence: an overall wrong-asset rate of 8.5% hid a risk of more than half among the few questions CAR answered under typos. E7 shows the limit of the procedure: when the same assets suffer from bad tags, informal phrasing, and stale edges at once, the product is conservative by up to a tenth of the scale, and a larger sample or a model with interaction terms is needed. The same view explains the router’s design: fuzzy resolution and learned intent raise the weakest factors, source repair adds redundancy around graph edges, and abstention converts unreadable identifiers from dangerous failures (evidence for the wrong pump) into safe ones (a request for clarification). It cannot do the same for an identifier that is wrong but valid, which needs context such as the unit or service to catch.'))

add(h1('Limitations'))
add(body('Both plants and all questions are synthetic. A test on real plant records or on questions written by engineers could not be run: the plant data available to the author are proprietary, and engineers’ time was not available. The real-text family brings real spellings into the benchmark, but from mining work orders, not refineries, and on synthetic questions. E7 shows the direction and size of the error under coupled failures, not its value at any real site. The resolver and noise generators were designed together; the held-out families were added one at a time, and each fix (CAR-v2, CAR-v3) is no longer held out for the family that prompted it. Dense retrieval used a static pretrained embedding; contextual encoders and GraphRAG systems, which need a language model to build and query a graph from text, were not compared. Evidence sets, not generated answers, were scored.'))

add(h1('Conclusion'))
add(body('Knowledge graphs help industrial maintenance retrieval when the question is recognized, the asset is identified, and the graph is current, and their reliability under those conditions can be predicted by treating retrieval as a series system. The prediction is accurate when component failures are independent and conservative when they coincide. A confidence-aware router that strengthens each stage and abstains when identity is uncertain dominated every fixed system on the conditions it was designed for and held up on real maintenance text. On synthetic noise it refused unreadable tags but was misled by plausible ones, and a fix for one noise family weakened it on another. Fifty calibration questions from the same plant predicted every one of these losses once every affected factor was re-measured. The next steps are questions written by plant engineers, contextual encoders, interaction terms, and a read-only pilot with calibration as its acceptance test.'))

add(h5('Data and Code Availability'))
add(body('The release contains the plant and question generators, all systems, the experiment and analysis scripts, configuration files, and per-question results for every experiment. [Repository URL and DOI to be added on deposit.] All data are synthetic; no proprietary or employer data were used.'))
add(h5('Acknowledgment'))
add(body('Claude (Anthropic) was used to design and implement the experiment code, to run the analyses, to draft and edit the text of all sections, and to produce the figures and tables from the experiment outputs. The author reviewed and verified the content and is responsible for it.'))
add(h5('References'))

REFD = {
 'lewis': 'P. Lewis <i>et al.</i>, “Retrieval-augmented generation for knowledge-intensive NLP tasks,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 33, 2020, pp. 9459-9474.',
 'edge': 'D. Edge <i>et al.</i>, “From local to global: A graph RAG approach to query-focused summarization,” arXiv:2404.16130, 2024.',
 'peng': 'B. Peng <i>et al.</i>, “Graph retrieval-augmented generation: A survey,” arXiv:2408.08921, 2024.',
 'pan': 'S. Pan, L. Luo, Y. Wang, C. Chen, J. Wang, and X. Wu, “Unifying large language models and knowledge graphs: A roadmap,” <i>IEEE Trans. Knowl. Data Eng.</i>, vol. 36, no. 7, pp. 3580-3599, Jul. 2024.',
 'ludwig': 'H. Ludwig, T. Schmidt, and M. Kühn, “An ontology-based retrieval augmented generation procedure for a voice-controlled maintenance assistant,” <i>Comput. Ind.</i>, vol. 169, Art. no. 104289, 2025.',
 'zhang1': 'H. Zhang, W. J. Schmidt, X. Shen, Q. Cao, S. Monka, and A. Paschke, “Knowledge graph construction towards a graph RAG-enhanced intelligent maintenance chatbot,” in <i>Proc. SEMANTiCS 2025 Workshops</i>, CEUR Workshop Proc., vol. 4064, 2025.',
 'zhang2': 'H. Zhang, X. Shen, W. J. Schmidt, A. Paschke, W. Yang, and E. Kharlamov, “SuSi-RAG: A hybrid graph RAG for equipment maintenance,” in <i>Proc. IEEE Int. Conf. Knowl. Graph (ICKG)</i>, 2026.',
 'keo': 'K. Ai, J. A. Karr Jr., M. Jiang, N. V. Chawla, and C. Wang, “KEO: Knowledge extraction on OMIn via knowledge graphs and RAG for safety-critical aviation maintenance,” arXiv:2510.05524, 2025.',
 'bm25': 'S. Robertson and H. Zaragoza, “The probabilistic relevance framework: BM25 and beyond,” <i>Found. Trends Inf. Retr.</i>, vol. 3, no. 4, pp. 333-389, 2009.',
 'dpr': 'V. Karpukhin <i>et al.</i>, “Dense passage retrieval for open-domain question answering,” in <i>Proc. EMNLP</i>, 2020, pp. 6769-6781.',
 'rrf': 'G. V. Cormack, C. L. A. Clarke, and S. Büttcher, “Reciprocal rank fusion outperforms Condorcet and individual rank learning methods,” in <i>Proc. 32nd Int. ACM SIGIR Conf.</i>, 2009, pp. 758-759.',
 'hybridrag': 'B. Sarmah, B. Hall, R. Rao, S. Patel, S. Pasquali, and D. Mehta, “HybridRAG: Integrating knowledge graphs and vector retrieval augmented generation for efficient information extraction,” arXiv:2408.04948, 2024.',
 'mandarapu': 'M. Mandarapu and S. Kunkunuru, “Knowledge graphs as the missing data layer for LLM-based industrial asset operations,” arXiv:2605.26874, 2026.',
 'chatpid': 'A. A. Alimin and A. M. Schweidtmann, “GraphRAG for engineering diagrams: ChatP&ID enables LLM interaction with P&IDs,” arXiv:2603.22528, 2026.',
 'wang': 'J. Wang, X. Cai, S. Zhu, and W. Han, “Research on a standard knowledge graph for oil and gas equipment integrity based on GraphRAG,” <i>Petroleum Sci. Bull.</i>, vol. 11, no. 5, pp. 1599-1611, 2026.',
 'jiang': 'B. Jiang, Z. Liu, N. Wang, Z. Li, Y. Shi, and B. Lin, “Process-oriented dual-layer knowledge GraphRAG for reservoir engineering decision support,” <i>Processes</i>, vol. 13, no. 10, Art. no. 3230, 2025.',
 'adaptive': 'S. Jeong, J. Baek, S. Cho, S. J. Hwang, and J. C. Park, “Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity,” in <i>Proc. NAACL-HLT</i>, 2024.',
 'selfrag': 'A. Asai, Z. Wu, Y. Wang, A. Sil, and H. Hajishirzi, “Self-RAG: Learning to retrieve, generate, and critique through self-reflection,” in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2024.',
 'geifman': 'Y. Geifman and R. El-Yaniv, “Selective classification for deep neural networks,” in <i>Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, vol. 30, 2017.',
 'fellegi': 'I. P. Fellegi and A. B. Sunter, “A theory for record linkage,” <i>J. Amer. Statist. Assoc.</i>, vol. 64, no. 328, pp. 1183-1210, 1969.',
 'wu': 'L. Wu, F. Petroni, M. Josifoski, S. Riedel, and L. Zettlemoyer, “Scalable zero-shot entity linking with dense entity retrieval,” in <i>Proc. EMNLP</i>, 2020, pp. 6397-6407.',
 'navarro': 'G. Navarro, “A guided tour to approximate string matching,” <i>ACM Comput. Surv.</i>, vol. 33, no. 1, pp. 31-88, 2001.',
 'iec61078': '<i>Reliability Block Diagrams</i>, IEC 61078:2016, 2016.',
 'iso14224': '<i>Petroleum, Petrochemical and Natural Gas Industries: Collection and Exchange of Reliability and Maintenance Data for Equipment</i>, ISO 14224:2016, 2016.',
 'rapidfuzz': 'M. Bachmann, “RapidFuzz,” software, v3.8.1, Zenodo, 2024, doi: 10.5281/zenodo.10938887.',
 'sklearn': 'F. Pedregosa <i>et al.</i>, “Scikit-learn: Machine learning in Python,” <i>J. Mach. Learn. Res.</i>, vol. 12, pp. 2825-2830, 2011.',
 'wordllama': 'D. L. Miller, “WordLlama: Recycled token embeddings from large language models,” software, 2024. [Online]. Available: https://github.com/dleemiller/wordllama',
 'mcnemar': 'Q. McNemar, “Note on the sampling error of the difference between correlated proportions or percentages,” <i>Psychometrika</i>, vol. 12, no. 2, pp. 153-157, 1947.',
 'maintnorm': 'T. Bikaun, M. Hodkiewicz, and W. Liu, “MaintNorm: A corpus and benchmark model for lexical normalisation and masking of industrial maintenance short text,” in <i>Proc. 9th Workshop Noisy User-Generated Text (W-NUT)</i>, 2024, pp. 58-67.',
 'efron': 'B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. New York, NY, USA: Chapman & Hall, 1993.',
}
# number references by first citation across the body, then format citations as [n] or [a]-[b]
_text = ''.join(content)
ORDER_K = []
for m in re.finditer('⟦([a-z0-9,]+)⟧', _text):
    for k in m.group(1).split(','):
        if k not in ORDER_K: ORDER_K.append(k)
assert set(ORDER_K) == set(REFD), (set(REFD) ^ set(ORDER_K))
NUM = {k: i + 1 for i, k in enumerate(ORDER_K)}
def _fmt(m):
    ns = sorted(NUM[k] for k in m.group(1).split(','))
    groups, start, prev = [], ns[0], ns[0]
    for n in ns[1:] + [None]:
        if n is not None and n == prev + 1: prev = n; continue
        groups.append(f'[{start}]' if start == prev else (f'[{start}], [{prev}]' if prev == start + 1 else f'[{start}]-[{prev}]'))
        if n is not None: start = prev = n
    return ', '.join(groups)
content = [re.sub('⟦([a-z0-9,]+)⟧', _fmt, c) for c in content]
add = content.append
REFS = [REFD[k] for k in ORDER_K]
for r in REFS: add(ref(r))

# ---------------------------------------------------------------- assemble (same scaffolding as the template)
title_p = f'<w:p><w:pPr><w:pStyle w:val="papertitle"/><w:spacing w:before="100" w:after="100"/><w:rPr></w:rPr></w:pPr>{runs(TITLE)}</w:p>'
doc = (head + title_p + ''.join(title_spacers) + sect_paras[0] + AUTHOR + author_sect + spacer_para + sect_paras[2]
       + ''.join(content) + body_sect + '<w:p><w:pPr><w:rPr></w:rPr></w:pPr></w:p>' + final_sect + '</w:body></w:document>')
OUT_DIR = 'build'
if os.path.exists(OUT_DIR): shutil.rmtree(OUT_DIR)
shutil.copytree(TPL, OUT_DIR)
open(f'{OUT_DIR}/word/document.xml', 'w', encoding='utf8').write(doc)
os.makedirs(f'{OUT_DIR}/word/media', exist_ok=True)
rels = open(f'{OUT_DIR}/word/_rels/document.xml.rels', encoding='utf8').read()
for rid, (path, _, _) in FIGS.items():
    shutil.copy(path, f'{OUT_DIR}/word/media/{rid}.png')
    rels = rels.replace('</Relationships>', f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{rid}.png"/></Relationships>')
open(f'{OUT_DIR}/word/_rels/document.xml.rels', 'w', encoding='utf8').write(rels)
core = f'{OUT_DIR}/docProps/core.xml'
c = open(core, encoding='utf8').read()
c = re.sub(r'<dc:title>.*?</dc:title>', '', c).replace('</cp:coreProperties>', f'<dc:title>{escape(TITLE)}</dc:title></cp:coreProperties>')
c = re.sub(r'<dc:creator>.*?</dc:creator>', '<dc:creator>Shivaprasad Sankesha Narayana</dc:creator>', c)
open(core, 'w', encoding='utf8').write(c)
out = 'Narayana_Predicting_KG_Retrieval_Reliability_IEEE_A4_rev2.docx'
# numbering: schema order fix and restarted footnote lettering for each table (num ids 8 and 9)
ORDER = ['start', 'numFmt', 'lvlRestart', 'pStyle', 'isLgl', 'suff', 'lvlText', 'lvlPicBulletId', 'legacy', 'lvlJc', 'pPr', 'rPr']
def fix_lvl(m):
    parts = [mm.group(0) for mm in re.finditer(r'<w:(\w+)(?:[^>]*/>|[^>]*>.*?</w:\1>)', m.group(2), re.S)]
    parts.sort(key=lambda p: ORDER.index(re.match(r'<w:(\w+)', p).group(1)))
    return m.group(1) + ''.join(parts) + '</w:lvl>'
npath = f'{OUT_DIR}/word/numbering.xml'; nx = open(npath, encoding='utf8').read()
extra = ''.join(f'<w:num w:numId="{n}"><w:abstractNumId w:val="4"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>' for n in (8, 9, 10, 11))
nx = nx.replace('</w:numbering>', extra + '</w:numbering>')
open(npath, 'w', encoding='utf8').write(re.sub(r'(<w:lvl [^>]*>)(.*?)</w:lvl>', fix_lvl, nx, flags=re.S))
if os.path.exists(out): os.remove(out)
with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
    for root, _, files in os.walk(OUT_DIR):
        for fn in files:
            full = os.path.join(root, fn); z.write(full, os.path.relpath(full, OUT_DIR))
print('wrote', out)

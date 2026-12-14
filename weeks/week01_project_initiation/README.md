# Week 1 — Project Initiation: one-page project plan

**Topic (from the brief):** *Detecting and Mitigating Fake News*
**Project name:** ClaimCheck: AI triage of political claims for a fact-checking desk

## Section 1 · Pre-mortem — "It is Week 11 and the project has failed. Why?"

| | |
|---|---|
| Most likely pitfall | **Underestimating data:** fake-news data is easy to find but hard to use honestly. Labels, leakage and licence problems surface late. |
| How it would happen | I train on a popular dataset, report 80%+ accuracy, and in Week 7 discover the model reads a field that is only known *after* the fact-check, so the result is worthless. |
| Action this week | Choose a dataset with documented labels and a licence (LIAR-PLUS, research use), and list every field with *when it becomes known* before writing any model code. |

## Section 2 · Four-part problem statement and feasibility

| Part | Statement |
|---|---|
| **Context** | A newsroom's fact-checking desk receives about 250 check-worthy political claims a week but can verify only about 50 (20%). |
| **Problem** | Researchers choose claims by gut feeling, so many false claims are never checked while effort goes to claims that turn out true. |
| **Objective** | Rank every incoming claim by its probability of being rated *pants-fire, false or barely-true*, so the desk checks the riskiest first. |
| **Success metric** | On an untouched test set, the top 20% of the ranking contains **≥ 60% false claims** (random selection: ~44%), and the ranking beats a text-only baseline in PR-AUC. |

| Feasibility question | Rating | Why |
|---|---|---|
| Is the data available? | 🟢 Green | LIAR-PLUS: 12.8k labelled PolitiFact claims, direct download from GitHub |
| Is it legal and ethical? | 🟡 Amber | Research-use licence (OK for coursework); claims are by public figures; political fairness must be checked |
| Is it technically doable in 11 weeks? | 🟢 Green | Text classification with scikit-learn on a laptop |
| Is there business value? | 🟢 Green | Directly saves researcher hours; value measurable in false claims found per week |

## Section 3 · Stakeholders and MoSCoW

| Stakeholder | What success means to them |
|---|---|
| Fact-checking researcher (customer) | A queue where most top items really need checking, with reasons they can understand |
| Head of the desk / editor-in-chief (sponsor) | More false claims debunked per week with the same team |
| Readers and the public (affected) | Fair treatment: no political side is checked more harshly because of the tool |

| Priority | Feature |
|---|---|
| **Must** | Ranked check-queue from claim text + metadata · honest held-out evaluation · leakage audit |
| **Should** | Explanation of each score · REST API for the newsroom CMS · fairness check by party |
| **Could** | Teaching mode ("can you beat the model?") · drift monitor |
| **Won't** | Automatic true/false verdicts published to readers · scraping social media · study of human trust in AI (needs ethics approval and participants) |

## Section 4 · MVP, milestones, risk register

**MVP (one sentence):** a script that ranks a CSV of claims by probability of being false and shows how many false claims the top 20% would have caught on unseen data.

| Week | Milestone |
|---|---|
| 3 | Data audited, leakage list written, design and stack fixed |
| 5 | Pipeline + naive/text baselines + first challenger logged in MLflow |
| 7 | Test-set evaluation, business case, fairness and drift checks; verdict |
| 9 | Documentation and handover pack complete |
| 11 | Report, repository and video submitted |

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Target leakage inflates results | High | High | List when each field becomes known; build leakage demos on purpose; automated leakage tests |
| Model is politically one-sided | Medium | High | Party excluded from inputs; error rates by party reported every release |
| Scope creep (social-media scraping, live news) | Medium | Medium | Check every new idea against the Must row |

## Code produced this week
None (planning only). Repository created with `README.md` and this plan.

## Progress presentation (given in Week 3, 3 slides)
1. Problem statement + success metric (table above).
2. Stakeholders and MoSCoW, highlighting the *Won't* list.
3. Pre-mortem risk (leakage) and what I did about it.

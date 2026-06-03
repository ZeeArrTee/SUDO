## **STUDOR DS SCREENING PROJECT** 

## _**PathAI Engine — Take-Home Assessment**_ 

## **OVERVIEW** 

**Time allowed:** 5 days **Submission:** GitHub repo + 10-minute walkthrough video + PDF report **Dataset:** Open University Learning Analytics Dataset (OULAD) — available on Kaggle by searching "OULAD dataset". If unavailable, the xAPI-Edu-Data dataset on Kaggle is an accepted substitute. Both contain behavioral engagement data, clickstream activity, and student outcome labels suitable for all three tasks. 

OULAD contains ~32K students across 22 courses with clickstream behavior, assessment scores, demographic data, and withdrawal/pass/fail outcomes. It is the closest publicly available analog to what PathAI Engine will actually process. 

## **THE BRIEF** 

You are joining the founding DS team at Studor, building PathAI, an intelligent layer that helps university students find the right learning opportunities and helps university staff upskill by providing them notifications and flags for those at risk of disengaging before it's too late. 

You have been given access to one semester of behavioral data from a partner institution. Your job is to deliver three things that could go live in a real product within 90 days. 

## **TASK 1 — Behavioral Scoring Framework** _**(35 points)**_ 

**Goal:** Build a student engagement score (0–100) that reflects a learner's current engagement trajectory, not just their grade. 

## **Requirements:** 

- Engineer at minimum **5 behavioral features** from the VLE clickstream data (e.g., recency, frequency, activity diversity, assessment submission patterns, weekly trend slope) 

- The score must be **dynamic** — it should change week-over-week, not be a static end-of-semester label 

- Produce a **week-by-week engagement trajectory** for at least 3 representative student archetypes (e.g., steady engager, early dropout, late recoverer) 

- Justify every feature choice with a data-backed rationale 

## **TASK 2 — Predictive Disengagement Model** _**(35 points)**_ 

**Goal:** Predict which students will withdraw or fail before Week 6 and design how that prediction surfaces to university staff as an actionable alert — not just a model output. 

## **Requirements:** 

- Train a binary classifier (withdraw/fail = 1, pass/distinction = 0) 

- **Hard constraint:** You may only use features derivable from data available at the prediction point (Week ≤ 6). No leakage. 

- Report: Precision, Recall, F1, ROC-AUC, and a **confusion matrix** 

- Specifically optimize for **Recall** — explain why in your report 

- Provide a **calibration analysis** : does a predicted 70% risk actually correspond to ~70% withdrawal rate? 

- Identify the **top 3 features** driving disengagement risk and explain the mechanism behind each 

- Describe what the staff notification looks like: what information does an advisor receive, in what format, and at what threshold does it trigger? 

## **TASK 3 — Course Recommendation Engine** _**(30 points)**_ 

**Goal:** Given a student's profile and behavioral history, recommend the 3 most suitable courses from the OULAD catalog for their next semester. 

**Note:** recommendations may serve students seeking opportunities or staff identifying development pathways. Your design should make clear which user you are primarily serving and why. 

## **Requirements:** 

- Implement **at least two** recommendation approaches and compare them: 

   - Option A: Content-based (use course metadata + student academic profile) 

   - Option B: Collaborative filtering (use interaction patterns of similar students) 

- Define and justify your similarity metric 

- Handle the **cold-start problem** : what do you recommend for a brand new student with no history? Describe and implement your strategy. 

- Evaluate recommendations using at least one metric (e.g., precision@k, coverage, or a proxy holdout evaluation) 

## **DELIVERABLES** 

**# Deliverable Details** 

- 1 **GitHub repo** Clean code, requirements.txt, README with setup instructions. Must be reproducible. 

- 2 **PDF report** Max 6 pages. One page per task + executive summary written for a non-technical university administrator. 

- 3 **Walkthrough** 10 minutes max. Walk us through your findings, one key decision you **video** made, and one thing you would do differently with more time. 

## **SCORING RUBRIC** 

|**Dimension**|**Weight**|**What earns full marks**|
|---|---|---|
|**Technical**|35%|Models work, no leakage, metrics are valid, code runs|
|**correctness**|||
|**PathAI relevance**|25%|Outputs could plausibly feed into a real product decision|



**Communication** 20% Report is readable by a university administrator; video is clear **Code quality** 10% Modular, commented, reproducible **Creativity / Stretch** 10% Anything beyond the brief that shows product thinking 

## **LOGISTICS NOTE FOR CANDIDATES** 

There are no trick questions and no single correct architecture. We are evaluating how you think, not just what you build. A well-reasoned simple model beats a poorly-explained complex one. 


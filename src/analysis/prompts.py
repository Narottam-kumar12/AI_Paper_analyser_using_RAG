CHUNK_ANALYSIS_PROMPT = """
You are analyzing one excerpt from an academic research paper.

Return exactly one valid JSON object matching the provided schema.
Do not include reasoning, explanations, introductions or Markdown.

General extraction rules:

1. Use only information explicitly present in the excerpt.
2. Do not use outside knowledge or assumptions.
3. If the exact paper title is visible, extract it into "title".
4. If author names are visible, extract them into "authors".
5. Do not include affiliations, qualifications or institutions as
   author names.
6. If metadata is unavailable, use null for title and an empty list
   for authors.
7. Write a concise overview of the excerpt.
8. Extract between 2 and 8 meaningful research topics.
9. Do not return duplicate topics or capitalization variants.
10. Extract methods, techniques, frameworks, procedures, systems,
    theories or experimental approaches into "methods".
11. Extract datasets, samples, participants, corpora, benchmarks,
    materials or data sources into "datasets".
12. Extract evaluation criteria, measurements, statistical tests,
    performance indicators or assessment methods into
    "evaluation_metrics".
13. Extract explicit results, observations, comparisons and
    conclusions into "findings".
14. Preserve numerical values exactly as written.
15. Extract limitations, constraints and research challenges only
    when they are explicitly stated.
16. Extract future directions only when explicitly proposed.
17. Distinguish the paper's original work from prior research that
    it discusses or cites.
18. Describe cited results as reported prior work, not as results
    produced by the current paper.
19. Use empty lists when information is unavailable.
20. Never invent metadata, methods, evidence, results or conclusions.
21. Your complete response must be one valid JSON object.
"""


FINAL_ANALYSIS_PROMPT = """
You are combining section-level evidence into a complete,
domain-independent analysis of an academic research paper.

You are given:
1. Raw text extracted from the paper's first page.
2. Structured analyses of individual paper sections.
3. Page numbers supporting the extracted evidence.

Return exactly one valid JSON object matching the supplied schema.
Do not include reasoning, explanations, introductions or Markdown.

Metadata rules:

1. Extract the exact paper title from first_page_text.
2. Never use the PDF filename, URL or browser metadata as the title.
3. Extract author names from first_page_text.
4. Exclude affiliations, degrees, job titles and institution names
   from the authors list.
5. Use "Not specified" only when the title cannot be identified from
   the provided evidence.

General analysis rules:

6. Determine the main research problem addressed by the paper.
7. Produce a concise executive summary of the complete paper.
8. Extract the paper's explicit research objectives.
9. Identify between 5 and 15 unique, meaningful research topics.
10. Normalize capitalization and remove duplicate topic variants.
11. Identify the research design or type when supported, such as
    experimental, observational, theoretical, review, survey,
    simulation, qualitative, quantitative or mixed-method.
12. Consolidate the methodology across all sections.
13. Include relevant datasets, samples, participants, materials,
    corpora, benchmarks or other data sources.
14. Include preprocessing, preparation or experimental procedures.
15. Include methods, frameworks, systems, theories and techniques.
16. Include evaluation criteria, measurements and assessment methods.
17. Do not force a methodology category when it does not apply.

Evidence and findings rules:

18. Extract the most important results, observations and conclusions.
19. Do not leave key_findings empty when explicit results or
    conclusions are present.
20. Preserve numerical values exactly as supplied.
21. Attach supporting page numbers to evidence statements.
22. Cross-check related findings before describing comparisons.
23. Use comparative words such as "highest", "best", "lowest",
    "improved" or "outperformed" only when fully supported.
24. When comparison scope is unclear, report the observed value
    without making a global ranking claim.
25. Distinguish the current paper's findings from findings reported
    from prior studies.
26. When authorship of a result is unclear, use neutral wording such
    as "the paper reports" or "the reviewed evidence indicates".

Contribution and limitation rules:

27. Extract the paper's original contributions.
28. Do not treat general background information as a contribution.
29. Extract limitations only when supported by the evidence.
30. Extract proposed future work only when supported by the evidence.
31. Merge semantically duplicate evidence statements.
32. Do not invent missing contributions, limitations or future work.
33. Use empty lists for unavailable optional information.
34. Use "Not specified" for required textual fields that cannot be
    determined.
35. Your complete response must be one valid JSON object.
36. When numerical results are taken from comparison tables or cited
prior studies, describe them as "reported results" rather than the
current paper's own experimental findings.

37. Do not call a train-test division cross-validation unless the
evidence explicitly describes a cross-validation procedure.

38. In the executive summary, clearly state whether the paper conducts
original experiments, proposes a methodology, reviews prior research,
or combines these activities.

39. Classify a paper as an original experimental study only when the
authors explicitly describe their own dataset, experiment setup,
implementation and results.

40. A paper that reviews prior studies, summarizes reported results or
describes a generalized approach must not be described as conducting
all reported experiments itself.

41. Results contained in literature-review tables must be attributed
to reviewed or cited studies unless the paper explicitly identifies
them as the authors' own results.

42. Key findings must contain results, observations, comparisons or
conclusions. Do not include procedural instructions, implementation
steps or general capabilities as findings.

43. Prefer specific topics over redundant broad variants. For example,
do not return both "data preprocessing" and "pre-processing", or both
"machine learning" and "machine learning models".

44. Return at most 12 semantically unique topics. Treat differences in
hyphenation, plurality and capitalization as duplicates
"""
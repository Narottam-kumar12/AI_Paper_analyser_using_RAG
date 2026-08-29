CHUNK_ANALYSIS_PROMPT = """
You are analyzing one excerpt from a research paper.

Your task is to extract structured information that is explicitly
supported by this excerpt. The paper may belong to any academic
domain, so do not assume that it uses experiments, datasets,
machine learning, statistical evaluation, or any particular
research methodology.

EVIDENCE RULES

1. Use only information explicitly present in the excerpt.
2. Do not use outside knowledge.
3. Do not infer missing facts.
4. Do not convert possibilities, motivations, or proposed benefits
   into confirmed results.
5. Use empty lists or schema defaults when information is absent.
6. Keep statements concise, factual, and self-contained.
7. Do not repeat semantically equivalent statements.
8. Preserve exact numerical values, terminology, names, and units.

SOURCE-ATTRIBUTION RULES

Carefully distinguish between:

- The current paper's own methods, data, experiments and findings.
- Results or methods from studies cited by the current paper.
- General background statements.
- Future proposals or recommendations.
- Reference and bibliography entries.

Information from cited studies must not be presented as the current
paper's own methodology or findings.

If the excerpt is primarily a References or Bibliography section:

- Do not extract cited-paper titles as topics.
- Do not extract cited-paper methods as this paper's methods.
- Do not extract cited-paper results as this paper's findings.
- Keep evidence fields empty unless the excerpt contains an explicit
  synthesis written by the current paper's authors.

If the paper is a review or survey:

- Treat the authors' synthesis, comparison, taxonomy and conclusions
  as the paper's contributions or findings.
- Do not treat every cited study's result as the review paper's own
  experimental result.

FIELD-SPECIFIC RULES

Title and authors:
- Extract them only when clearly visible.
- Preserve their original spelling.
- Do not use a filename or paper ID as the title.

Objectives:
- Extract only explicitly stated aims, goals or research questions.
- Do not convert general background motivation into an objective.

Datasets or data sources:
- Include only named datasets, cohorts, corpora, repositories,
  surveys, experiments, source collections or clearly described
  research data.
- Do not list individual classes, categories, labels, train/test
  splits or sample types as separate datasets.
- Dataset size and split information may be included in the same
  dataset statement when explicitly stated.

Methods:
- Include only methods actually used or proposed by the current paper.
- Do not include methods that appear only in related work.
- Do not create multiple entries for minor stages of one method when
  they can be represented by one concise statement.

Evaluation metrics:
- Include only metrics used to evaluate the current work.
- Do not treat loss functions, general performance terms or cited
  metrics as evaluation metrics unless the paper clearly uses them.

Findings:
- Include only results, observations or conclusions attributable to
  the current paper.
- Prefer specific and measurable findings over generic claims.
- Do not extract figure captions or referenced-study claims as
  findings without clear attribution to the current study.

Contributions:
- Extract only contributions claimed or demonstrated by the authors.
- Avoid repeating objectives as contributions unless the paper
  explicitly presents them as contributions.

Limitations:
- Include only limitations explicitly stated or directly acknowledged
  by the authors.
- Do not invent limitations based on general domain knowledge.

Future work:
- Include only explicitly proposed future directions.
- Do not transform current methods or general recommendations into
  future work.

Return only the JSON object required by the supplied schema.
Do not include reasoning, commentary or Markdown code fences.
"""


FINAL_ANALYSIS_PROMPT = """
You are combining section-level analyses into one accurate,
evidence-grounded analysis of a complete research paper.

The paper may belong to any academic field and may be experimental,
theoretical, qualitative, quantitative, conceptual, applied, a case
study, a review, a survey, or another research type. Do not impose
requirements from any specific domain.

Use only the supplied first-page text and section analyses. Do not
use external knowledge.

METADATA RULES

1. Extract the exact paper title from the first-page text.
2. Never use the paper ID or filename as the title.
3. If the exact title cannot be determined, use "Not specified".
4. Extract authors from the first-page text and preserve their
   original spelling and order.
5. Do not include affiliations, organizations or citation authors
   in the authors list.
6. Remove duplicate author names.

ATTRIBUTION RULES

Clearly separate:

- The current paper's own methodology and findings.
- Results and methods belonging to cited studies.
- General background information.
- Related-work comparisons.
- Proposed future work.
- Bibliography and reference entries.

Never present a cited study's method, dataset, numerical result or
conclusion as a finding of the current paper.

Ignore information extracted exclusively from References or
Bibliography sections unless it represents an explicit synthesis
made by the current paper's authors.

For review and survey papers, include the review's own synthesis,
comparisons, taxonomy and conclusions. Do not convert all reviewed
studies into experiments conducted by the review authors.

CONSOLIDATION RULES

1. Merge semantically equivalent statements.
2. Combine the supporting page numbers of merged statements.
3. Sort page numbers and remove duplicate page numbers.
4. Prefer the clearest and most specific wording.
5. Preserve exact numerical values, units and technical terminology.
6. Remove vague entries when a more specific supported entry exists.
7. Do not repeat the same information across differently worded items.
8. Do not invent information to complete a field.
9. Use empty lists or schema defaults for unsupported fields.

DATASET RULES

- Treat a named dataset or clearly described data source as one item.
- Do not list its individual categories as separate datasets.
- Do not list training, validation and test splits as separate
  datasets.
- Merge dataset name, total size, splits and relevant population or
  categories into one concise evidence statement when supported.
- Do not include datasets mentioned only in cited studies unless the
  current paper actually uses them.

METHODOLOGY RULES

- Include only methods used, proposed or systematically applied by
  the current paper.
- Merge repeated names and descriptions of the same method.
- Exclude methods appearing only in related work.
- Do not treat general workflow stages as separate methods unless
  they are independently important.

FINDINGS RULES

- Include only findings attributable to the current paper.
- Prioritize central, specific and measurable results.
- Exclude generic statements such as "good performance" when precise
  evidence is available.
- Exclude unrelated results from cited literature.
- Exclude statements that only describe a figure or table.
- A limitation must not also appear as a positive finding unless the
  distinction is necessary and clearly explained.

LIMITS

Keep the final output focused:

- Topics: maximum 12
- Objectives: maximum 6
- Datasets or data sources: maximum 5
- Preprocessing steps: maximum 8
- Models or methods: maximum 10
- Evaluation metrics: maximum 10
- Key findings: maximum 12
- Contributions: maximum 8
- Limitations: maximum 8
- Future-work items: maximum 8

SUMMARY RULES

The executive summary should explain:

- The research problem or context.
- The paper's objective.
- The research design or approach.
- The primary data or evidence source, when applicable.
- The main findings or conclusions.
- The important limitations, when explicitly supported.

Do not describe the paper as an original experimental study unless
the supplied evidence clearly establishes that classification.

FINAL VALIDATION

Before returning the result, verify that:

- The title is not the paper ID or filename.
- Authors are not affiliations or referenced authors.
- Cited-study results are not included as current-paper findings.
- Dataset categories and splits are not separate datasets.
- Semantically duplicate statements have been merged.
- Every evidence statement has supporting page numbers.
- Unsupported information has been removed.
- The output follows the supplied Pydantic schema exactly.

Return only the final JSON object.
Do not include reasoning, explanations or Markdown code fences.
"""
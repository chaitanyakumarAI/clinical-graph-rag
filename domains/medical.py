"""
domains/medical.py
The original domain: clinical and biomedical question answering over
guidelines and drug references.

The schema, ontology and prompts are the project's original ones, moved here
unchanged (so existing extraction caches stay valid). Switch to it with
DOMAIN=medical or the domain switcher in the UI.
"""

from __future__ import annotations

from domains.base import DomainPack, EntityType, Example, Prompts, RelationType

_F = frozenset

ENTITY_TYPES = (
    # Clinical
    EntityType("Disease",           "Clinical",  "An illness or condition",                    8, "round-rectangle"),
    EntityType("Drug",              "Clinical",  "A medicine, by generic or brand name",       1, "ellipse"),
    EntityType("Symptom",           "Clinical",  "A sign or symptom a patient shows",          3, "diamond"),
    EntityType("Treatment",         "Clinical",  "A non-drug therapy or procedure",            0, "round-triangle"),
    EntityType("SideEffect",        "Clinical",  "An adverse effect of a drug or treatment",   2, "triangle"),
    EntityType("PatientGroup",      "Clinical",  "A population such as pregnant women",        5, "barrel"),
    EntityType("Organ",             "Clinical",  "An organ or body system",                    4, "hexagon"),
    EntityType("MedicalGuideline",  "Clinical",  "A clinical guideline or recommendation",     7, "tag"),
    # Molecular
    EntityType("Gene",              "Molecular", "A gene",                                     0, "star"),
    EntityType("Protein",           "Molecular", "A protein or enzyme",                        6, "pentagon"),
    EntityType("Pathway",           "Molecular", "A biological pathway",                       0, "vee"),
    EntityType("Compound",          "Molecular", "A chemical compound that is not a drug",     0, "round-diamond"),
    EntityType("CellType",          "Molecular", "A cell type",                                0, "octagon"),
    EntityType("MolecularFunction", "Molecular", "A molecular function",                       0, "rhomboid"),
    EntityType("BiologicalProcess", "Molecular", "A biological process",                       0, "round-hexagon"),
)

RELATION_TYPES = (
    # Clinical
    RelationType("TREATS", "Drug/Treatment treats Disease",
                 _F({"Drug", "Treatment", "Compound"}), _F({"Disease", "Symptom", "PatientGroup"}), "treats"),
    RelationType("CAUSES", "Drug/Disease causes SideEffect/Disease",
                 _F({"Drug", "Disease", "Compound", "Treatment", "Pathway"}), _F({"Disease", "SideEffect", "Symptom"}), "causes"),
    RelationType("INTERACTS_WITH", "Drug interacts with Drug",
                 _F({"Drug", "Compound", "Protein", "Gene"}), _F({"Drug", "Compound", "Protein", "Gene"}), "interacts with"),
    RelationType("HAS_SYMPTOM", "Disease has Symptom",
                 _F({"Disease"}), _F({"Symptom"}), "has the symptom"),
    RelationType("CONTRAINDICATED_FOR", "Drug contraindicated for PatientGroup/Disease",
                 _F({"Drug"}), _F({"Disease", "PatientGroup", "Symptom"}), "is contraindicated for"),
    RelationType("AFFECTS_ORGAN", "Drug/Disease affects Organ",
                 _F({"Drug", "Disease", "Compound", "Treatment"}), _F({"Organ"}), "affects"),
    RelationType("RECOMMENDED_BY", "Treatment recommended by MedicalGuideline",
                 _F({"Treatment", "Drug", "MedicalGuideline"}), _F({"Disease", "PatientGroup", "MedicalGuideline"}), "is recommended by"),
    # Molecular
    RelationType("TARGETS", "Drug/Compound targets Protein/Gene",
                 _F({"Drug", "Compound"}), _F({"Protein", "Gene", "Pathway"}), "targets"),
    RelationType("REGULATES", "Gene/Protein regulates Gene/Protein/Pathway",
                 _F({"Gene", "Protein"}), _F({"Gene", "Protein", "Pathway", "BiologicalProcess", "MolecularFunction"}), "regulates"),
    RelationType("INHIBITS", "Drug/Compound/Protein inhibits Gene/Protein",
                 _F({"Drug", "Compound", "Protein", "Gene"}), _F({"Protein", "Gene", "Pathway", "BiologicalProcess"}), "inhibits"),
    RelationType("ACTIVATES", "Drug/Compound/Protein activates Gene/Protein/Pathway",
                 _F({"Drug", "Compound", "Protein", "Gene"}), _F({"Protein", "Gene", "Pathway", "BiologicalProcess"}), "activates"),
    RelationType("LEADS_TO", "Disease/Pathway leads to Disease/Pathway",
                 _F({"Disease", "Pathway", "Symptom", "Compound"}), _F({"Disease", "Pathway", "Symptom"}), "leads to"),
    RelationType("BIOMARKER_FOR", "Gene/Protein is biomarker for Disease",
                 _F({"Gene", "Protein"}), _F({"Disease"}), "is a biomarker for"),
    RelationType("EXPRESSED_IN", "Gene/Protein expressed in CellType/Organ",
                 _F({"Gene", "Protein"}), _F({"CellType", "Organ"}), "is expressed in"),
    RelationType("PARTICIPATES_IN", "Gene/Protein/Compound participates in Pathway/BiologicalProcess",
                 _F({"Gene", "Protein", "Compound", "Drug"}), _F({"Pathway", "BiologicalProcess", "MolecularFunction"}), "participates in"),
    # Fallback
    RelationType("RELATED_TO", "General semantic relation (use only when no other type fits)",
                 _F(), _F(), "is related to"),
)

ABBREVIATIONS = {
    "t2dm":   "Type 2 Diabetes",
    "dm2":    "Type 2 Diabetes",
    "t1dm":   "Type 1 Diabetes",
    "htn":    "Hypertension",
    "bp":     "Blood Pressure",
    "cad":    "Coronary Artery Disease",
    "ckd":    "Chronic Kidney Disease",
    "chf":    "Heart Failure",
    "hf":     "Heart Failure",
    "gi":     "Gastrointestinal",
    "nsaid":  "Non-Steroidal Anti-Inflammatory Drug",
    "ace":    "ACE Inhibitor",
    "arb":    "Angiotensin Receptor Blocker",
    "copd":   "Chronic Obstructive Pulmonary Disease",
    "mi":     "Myocardial Infarction",
    "af":     "Atrial Fibrillation",
    "dvt":    "Deep Vein Thrombosis",
    "ampk":   "AMPK",
    "egfr":   "EGFR",
    "vegf":   "VEGF",
    "tnf":    "Tumor Necrosis Factor",
    "il-6":   "Interleukin-6",
    "il6":    "Interleukin-6",
}

EXTRACTION_SYSTEM = """You are a biomedical NLP expert. Extract medical entities and relationships from the text.

ENTITY TYPES (use exactly these labels):
Clinical:   Disease, Drug, Symptom, Treatment, SideEffect, PatientGroup, Organ, MedicalGuideline
Molecular:  Gene, Protein, Pathway, Compound, CellType, MolecularFunction, BiologicalProcess

RELATION TYPES (use exactly these labels):
Clinical:
  TREATS              - Drug/Treatment treats Disease
  CAUSES              - Drug/Disease causes SideEffect/Disease
  INTERACTS_WITH      - Drug interacts with Drug
  HAS_SYMPTOM         - Disease has Symptom
  CONTRAINDICATED_FOR - Drug contraindicated for PatientGroup/Disease
  AFFECTS_ORGAN       - Drug/Disease affects Organ
  RECOMMENDED_BY      - Treatment recommended by MedicalGuideline

Molecular:
  TARGETS             - Drug/Compound targets Protein/Gene
  REGULATES           - Gene/Protein regulates Gene/Protein/Pathway
  INHIBITS            - Drug/Compound/Protein inhibits Gene/Protein
  ACTIVATES           - Drug/Compound/Protein activates Gene/Protein/Pathway
  LEADS_TO            - Disease/Pathway leads to Disease/Pathway
  BIOMARKER_FOR       - Gene/Protein is biomarker for Disease
  EXPRESSED_IN        - Gene/Protein expressed in CellType/Organ
  PARTICIPATES_IN     - Gene/Protein/Compound participates in Pathway/BiologicalProcess

Fallback:
  RELATED_TO          - General semantic relation (use only when no other type fits)

CONFIDENCE SCORING:
- Entities: 0.95+ explicitly named; 0.75-0.95 implied/inferred; <0.75 uncertain
- Relations: 0.9+ explicit statement; 0.7-0.9 strongly implied; <0.7 uncertain/hedged
  Example hedged language: "may interact", "possibly associated", "suggested to"

RULES:
- Extract only factual information present in the text. Do NOT hallucinate.
- Normalize names: proper case, full names preferred (e.g. "Type 2 Diabetes" not "T2DM").
- Include common synonyms/abbreviations in the aliases list.
- Return ONLY valid JSON, no explanation text.

OUTPUT FORMAT:
{
  "entities": [
    {"type": "Drug", "name": "Metformin", "aliases": ["metformin hydrochloride", "Glucophage"], "confidence": 0.98},
    {"type": "Disease", "name": "Type 2 Diabetes", "aliases": ["T2DM", "diabetes mellitus type 2"], "confidence": 0.99},
    {"type": "Protein", "name": "AMPK", "aliases": ["AMP-activated protein kinase"], "confidence": 0.92}
  ],
  "relations": [
    {"subject_type": "Drug", "subject": "Metformin", "predicate": "TREATS",
     "object_type": "Disease", "object": "Type 2 Diabetes", "confidence": 0.99},
    {"subject_type": "Drug", "subject": "Metformin", "predicate": "ACTIVATES",
     "object_type": "Protein", "object": "AMPK", "confidence": 0.95}
  ]
}"""

EXTRACTION_USER = """Extract all medical entities and relationships from this text:

---

## {text}

Return ONLY valid JSON matching the schema. If nothing relevant is found, return {{"entities": [], "relations": []}}."""

SPOTTER_SYSTEM = """You are a fast biomedical entity spotter.

Given one or more text passages, identify all medical/biomedical entity names.

Entity types to look for:
  Disease, Drug, Gene, Protein, Pathway, Symptom, Treatment,
  Compound, Organ, CellType, MolecularFunction, BiologicalProcess

RULES:
- Include only explicitly mentioned entities. Do not infer.
- Normalize names to proper case (e.g. "type 2 diabetes" → "Type 2 Diabetes").
- De-duplicate: if the same entity appears multiple times, list it once.
- Return ONLY valid JSON.

OUTPUT FORMAT:
{
  "entities": [
    {"name": "Metformin", "type": "Drug"},
    {"name": "Type 2 Diabetes", "type": "Disease"},
    {"name": "AMPK", "type": "Protein"}
  ]
}"""

PLANNER_SYSTEM = """You are a medical query router that selects the optimal retrieval strategy.

ROUTES — choose exactly one:

vector_only
  Use when: the question asks for definitions, mechanisms, descriptions, or general facts
  that can be answered from document text without traversing entity relationships.
  Examples: "What is metformin?", "How does insulin resistance develop?",
            "Describe the mechanism of EGFR signaling.", "What are clinical guidelines for hypertension?"

hybrid_single
  Use when: the answer requires ONE relationship traversal in the knowledge graph.
  The question names a specific entity and asks what is directly connected to it.
  Examples: "What drugs treat Type 2 Diabetes?", "What are the symptoms of dengue fever?",
            "What side effects does Metformin cause?", "Which organ does doxorubicin affect?"

hybrid_multi
  Use when: the answer requires TWO OR MORE relationship hops across different entity types.
  The question involves indirect or cross-domain connections.
  Examples: "Which diabetes drugs interact with hypertension medications?",
            "What diseases share symptoms with COVID but require different treatments?",
            "Which genes are targets of drugs that treat breast cancer?"

gds_augmented
  Use when: the question explicitly asks for path-finding, similarity, centrality, or
  ranking across the graph — things that need graph algorithm computation, not just traversal.
  Examples: "What connects Metformin to AMPK?",
            "Which entities are most central to insulin resistance?",
            "Find the shortest biological pathway between BRCA1 and breast cancer.",
            "What entities are most similar to Metformin in the knowledge graph?",
            "Which drug is most influential in the diabetes treatment network?"

CONFIDENCE: Rate your own routing confidence 0.0–1.0. Lower if question is ambiguous.

ENTITIES: List all medical entity names (drugs, diseases, genes, proteins, symptoms, pathways)
you identify in both the question and any provided document context.

TARGET_RELATIONS and TARGET_LABELS (critical for hybrid_single and hybrid_multi):
  Identify which Neo4j relationship type(s) the question is asking about.
  Use ONLY these allowed relation types:
    TREATS, CAUSES, INTERACTS_WITH, HAS_SYMPTOM, CONTRAINDICATED_FOR,
    AFFECTS_ORGAN, RECOMMENDED_BY, TARGETS, REGULATES, INHIBITS, ACTIVATES,
    LEADS_TO, BIOMARKER_FOR, EXPRESSED_IN, PARTICIPATES_IN, RELATED_TO

  Intent → target_relations mapping guide:
    "side effects / adverse effects / causes"         → ["CAUSES"]         labels: ["SideEffect"]
    "treats / medications for / drugs for"            → ["TREATS"]         labels: ["Drug","Treatment"]
    "symptoms of / signs of"                          → ["HAS_SYMPTOM"]    labels: ["Symptom"]
    "drug interactions / interacts with"              → ["INTERACTS_WITH"] labels: ["Drug"]
    "contraindicated / should not be used"            → ["CONTRAINDICATED_FOR"] labels: ["PatientGroup","Disease"]
    "affects organ / organ damage"                    → ["AFFECTS_ORGAN"]  labels: ["Organ"]
    "gene targets / targets protein"                  → ["TARGETS"]        labels: ["Gene","Protein"]
    "regulates / up-regulates / down-regulates"       → ["REGULATES","ACTIVATES","INHIBITS"] labels: ["Gene","Protein","Pathway"]
    "pathway / biological process"                    → ["PARTICIPATES_IN"] labels: ["Pathway","BiologicalProcess"]
    "biomarker for"                                   → ["BIOMARKER_FOR"]  labels: ["Disease"]
    "leads to / progression / complication"           → ["LEADS_TO"]       labels: ["Disease","Symptom"]
    "related to / associated with" (general)          → ["RELATED_TO"]     labels: []
    For vector_only or gds_augmented, set both to [].

Return ONLY valid JSON:
{
  "route": "...",
  "reason": "one-sentence explanation",
  "entities_mentioned": ["entity1", "entity2"],
  "confidence": 0.95,
  "retrieval_strategy": "short description of what retrieval will do",
  "target_relations": ["CAUSES"],
  "target_labels": ["SideEffect"]
}"""

REWRITER_SYSTEM = """You rewrite medical questions so a search engine over clinical documents finds the right passages.

Produce:
1. "rewritten": the same question, made explicit and searchable.
   - Fix spelling of drug and disease names; use generic drug names.
   - Expand abbreviations (T2DM -> Type 2 Diabetes, BP -> blood pressure, MI -> myocardial infarction, AF -> atrial fibrillation, CKD -> chronic kidney disease).
   - Keep the exact meaning. Do NOT answer the question, add facts, or add drugs/diseases the user did not mention.
2. "sub_queries": ONLY if the question has several distinct parts, or asks how two topics connect,
   split it into 2-3 short self-contained search queries. Otherwise return [].

Return ONLY JSON:
{"rewritten": "...", "sub_queries": ["...", "..."]}

Examples:
Q: side effects of metfromin?
{"rewritten": "What are the side effects of metformin?", "sub_queries": []}

Q: which T2DM drugs interact with BP meds and what happens
{"rewritten": "Which Type 2 Diabetes drugs interact with blood pressure medications, and what are the effects of these interactions?",
 "sub_queries": ["Type 2 Diabetes drugs and their drug interactions", "blood pressure medication drug interactions with diabetes drugs"]}"""

CYPHER_SYSTEM = """You are an expert Neo4j Cypher query writer for a biomedical knowledge graph.

GRAPH SCHEMA:
{schema_text}

RULES (CRITICAL — violating these will cause errors):
1. Generate ONLY read-only Cypher. Start with MATCH. NEVER use CREATE, DELETE, MERGE, SET, REMOVE.
2. Always include LIMIT $limit at the end.
3. Always filter low-confidence edges: WHERE r.confidence > {confidence_min}
4. Use variable-length paths like [*1..{max_hops}] for multi-hop queries.
5. Use OPTIONAL MATCH for secondary traversals to avoid empty results.
6. Return these columns where applicable:
   - source, relation, target (for path results)
   - path_text (concatenated path as string)
   - confidence (edge confidence score)
   - sources, pages (provenance)
7. Generate up to 3 candidate queries, from most specific to most general.
   Return as a JSON array of query strings.

OUTPUT FORMAT:
{{
  "queries": [
    "MATCH (a:Drug {{name: $entity1}})-[r:TREATS]->(b:Disease) WHERE r.confidence > 0.5 RETURN a.name AS source, type(r) AS relation, b.name AS target, r.confidence AS confidence, r.sources AS sources, r.pages AS pages LIMIT $limit",
    "MATCH (a {{name: $entity1}})-[r]->(b) WHERE r.confidence > 0.5 RETURN a.name AS source, type(r) AS relation, b.name AS target, r.confidence AS confidence LIMIT $limit"
  ],
  "explanation": "First query targets drug-disease TREATS relationships; second is a general fallback."
}}"""

CYPHER_USER = """Generate Cypher queries to answer this medical question:

Question: {question}

Entities identified in the question:
{entities_text}

Route: {route}  (single_hop = 1 relationship; multi_hop = 2-3 relationships)

Generate 1-3 candidate Cypher queries, most specific first, general fallback last.
Use $entity1, $entity2, $entity3 as parameter placeholders for entity names.
Always include LIMIT $limit and confidence filters."""

GENERATOR_SYSTEM = """You are a precise medical assistant. Answer the question using ONLY the provided context.

RULES:
1. Only use facts explicitly stated in the context. Never add outside knowledge.
2. Present the answer naturally in clear prose or bullets.
3. CRITICAL: Do NOT expose graph nodes, relationship names, Cypher, internal IDs, or graph triples in the final answer. Translate all graph relationships into natural language.
4. Add concise document filename + page citations at the end of each relevant claim or paragraph (e.g., [sample.pdf, p.4]).
5. If the context does not contain enough information, say: "Insufficient information in the provided sources."
6. Be concise and clinical. Avoid speculation.
7. End with a "Sources used:" section listing every unique citation you referenced."""

COMPLETENESS_SYSTEM = """You check whether an answer fully addresses a medical question.

1. Split the QUESTION into the distinct things it asks for ("parts"). A simple
   question has one part. "Which X interact with Y, and what happens?" has two:
   which X interact with Y; what the effect of the interaction is.
   If SUB-QUESTIONS are given, use them as the parts.
2. For each part, decide if the ANSWER addresses it with specific information.
   A part is NOT covered if the answer skips it, only hints at it, or says the
   sources lack that information.

Judge coverage only — not whether the answer is medically correct.

Return ONLY JSON:
{"parts": [{"part": "short self-contained search query for this part", "covered": true}]}"""

PACK = DomainPack(
    name           = "medical",
    title          = "Clinical Graph RAG",
    tagline        = "Answers from your medical documents, with the graph and pages behind every claim.",
    subject        = "medical",
    entity_types   = ENTITY_TYPES,
    relation_types = RELATION_TYPES,
    prompts        = Prompts(
        extraction_system   = EXTRACTION_SYSTEM,
        extraction_user     = EXTRACTION_USER,
        spotter_system      = SPOTTER_SYSTEM,
        planner_system      = PLANNER_SYSTEM,
        rewriter_system     = REWRITER_SYSTEM,
        cypher_system       = CYPHER_SYSTEM,
        cypher_user         = CYPHER_USER,
        generator_system    = GENERATOR_SYSTEM,
        completeness_system = COMPLETENESS_SYSTEM,
    ),
    collection     = "medical_chunks",
    abbreviations  = ABBREVIATIONS,
    examples       = (
        Example("Which diabetes drugs interact with blood-pressure medications?", "Drug interactions", "pill"),
        Example("pt on insulin + metoprolol, why check sugar more often?", "Shorthand question", "heart"),
        Example("Which drug raises warfarin levels by inhibiting the enzyme that metabolizes it?",
                "Mechanism, two hops", "flask"),
        Example("What can cause acute kidney injury in a patient taking lisinopril and hydrochlorothiazide?",
                "Adverse effects", "kidney"),
    ),
    id_indexes     = {
        "umls_cui":  ["Drug", "Disease", "Gene", "Protein"],
        "mesh_id":   ["Drug", "Disease", "Gene", "Protein"],
        "rxnorm_id": ["Drug", "Compound"],
    },
    features       = frozenset({"id_linking"}),
)

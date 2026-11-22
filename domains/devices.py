"""
domains/devices.py
Device troubleshooting: answers from product manuals and service guides.

The reasoning has the same shape as the medical domain:
    problem / error code  →  cause  →  fix  (+ parts, tools, safety warnings)
which maps one-to-one onto symptom → disease → treatment (+ drugs,
contraindications). Only the schema, prompts and examples differ.
"""

from __future__ import annotations

from domains.base import DomainPack, EntityType, Example, Prompts, RelationType

_F = frozenset

ENTITY_TYPES = (
    # Diagnosis
    EntityType("Problem",       "Diagnosis", "What the user notices: won't drain, overheating, no Wi-Fi", 3, "diamond"),
    EntityType("ErrorCode",     "Diagnosis", "A code or indicator the device shows: E21, blinking red LED", 2, "triangle"),
    EntityType("Cause",         "Diagnosis", "The underlying reason: clogged drain filter, worn battery",   8, "round-rectangle"),
    # Repair
    EntityType("Fix",           "Repair",    "A procedure that solves or works around a cause: clean the filter, factory reset", 1, "ellipse"),
    EntityType("Part",          "Repair",    "A replacement part or accessory, often with a part number: drain pump DP-21", 6, "pentagon"),
    EntityType("Tool",          "Repair",    "A tool a fix needs: Phillips screwdriver, multimeter",       0, "octagon"),
    EntityType("SafetyWarning", "Repair",    "A hazard or safety instruction: unplug before servicing",    7, "tag"),
    # Product
    EntityType("Device",        "Product",   "A product or model: AquaWash 7 washing machine, Nimbus X2 router", 5, "barrel"),
    EntityType("Component",     "Product",   "A part of a device: drain pump, battery, Wi-Fi module, firmware", 4, "hexagon"),
    EntityType("Setting",       "Product",   "A mode or option: Eco mode, 5 GHz band, automatic updates",  0, "star"),
)

_DIAG = {"Problem", "ErrorCode"}

RELATION_TYPES = (
    RelationType("PRODUCES", "Cause/Setting produces a Problem/ErrorCode",
                 _F({"Cause", "Setting"}), _F(_DIAG), "produces"),
    RelationType("INDICATES", "ErrorCode/Problem indicates a Cause",
                 _F(_DIAG), _F({"Cause"}), "indicates"),
    RelationType("LEADS_TO", "Cause/Problem leads to another Cause/Problem if ignored",
                 _F({"Cause", "Problem"}), _F({"Cause", "Problem"}), "leads to"),
    RelationType("AFFECTS", "Cause/Problem affects a Component/Device",
                 _F({"Cause", "Problem", "ErrorCode"}), _F({"Component", "Device"}), "affects"),
    RelationType("RESOLVES", "Fix/Part/Setting resolves a Problem/ErrorCode/Cause",
                 _F({"Fix", "Part", "Setting"}), _F({"Problem", "ErrorCode", "Cause"}), "resolves"),
    RelationType("PREVENTS", "Fix/Setting prevents a Cause/Problem (maintenance)",
                 _F({"Fix", "Setting"}), _F({"Cause", "Problem", "ErrorCode"}), "prevents"),
    RelationType("REQUIRES_PART", "Fix requires a Part",
                 _F({"Fix"}), _F({"Part"}), "requires the part"),
    RelationType("REQUIRES_TOOL", "Fix requires a Tool",
                 _F({"Fix"}), _F({"Tool"}), "requires the tool"),
    RelationType("REPLACES", "Part replaces a Component",
                 _F({"Part"}), _F({"Component"}), "replaces"),
    RelationType("COMPATIBLE_WITH", "Part is compatible with a Device",
                 _F({"Part"}), _F({"Device"}), "is compatible with"),
    RelationType("HAS_COMPONENT", "Device has a Component",
                 _F({"Device", "Component"}), _F({"Component"}), "has the component"),
    RelationType("HAS_WARNING", "Fix/Component/Part/Device carries a SafetyWarning",
                 _F({"Fix", "Component", "Part", "Device"}), _F({"SafetyWarning"}), "carries the warning"),
    RelationType("ADJUSTS", "Fix changes a Setting",
                 _F({"Fix"}), _F({"Setting"}), "changes the setting"),
    RelationType("RELATED_TO", "General relation (use only when no other type fits)",
                 _F(), _F(), "is related to"),
)

ABBREVIATIONS = {
    "led":   "LED",
    "psu":   "Power Supply Unit",
    "ssd":   "SSD",
    "hdd":   "Hard Disk Drive",
    "ram":   "RAM",
    "cpu":   "CPU",
    "gpu":   "GPU",
    "bios":  "BIOS",
    "usb":   "USB",
    "usb-c": "USB-C",
    "wifi":  "Wi-Fi",
    "wi-fi": "Wi-Fi",
    "bt":    "Bluetooth",
    "fw":    "Firmware",
    "ac":    "AC",
    "hvac":  "HVAC",
    "ssid":  "SSID",
    "dns":   "DNS",
    "dhcp":  "DHCP",
    "wps":   "WPS",
}

EXTRACTION_SYSTEM = """You are an expert at reading product manuals and service guides. Extract troubleshooting entities and relationships from the text.

ENTITY TYPES (use exactly these labels):
Diagnosis:  Problem, ErrorCode, Cause
Repair:     Fix, Part, Tool, SafetyWarning
Product:    Device, Component, Setting

  Problem       - what the user notices ("Water does not drain", "Laptop overheats")
  ErrorCode     - a code or indicator the device shows ("E21", "Blinking red LED")
  Cause         - the underlying reason ("Clogged drain filter", "Worn battery")
  Fix           - a procedure that solves or works around a cause ("Clean the drain filter")
  Part          - a replacement part or accessory ("Drain pump DP-21", "65 W USB-C charger")
  Tool          - a tool a fix needs ("Phillips screwdriver", "Multimeter")
  SafetyWarning - a hazard or safety instruction ("Unplug before servicing")
  Device        - a product or model ("AquaWash 7 washing machine")
  Component     - a part of a device ("Drain pump", "Battery", "Firmware")
  Setting       - a mode or option ("Eco mode", "5 GHz band")

RELATION TYPES (use exactly these labels):
Diagnosis:
  PRODUCES        - Cause/Setting produces Problem/ErrorCode
  INDICATES       - ErrorCode/Problem indicates Cause
  LEADS_TO        - Cause/Problem leads to another Cause/Problem if ignored
  AFFECTS         - Cause/Problem/ErrorCode affects Component/Device

Repair:
  RESOLVES        - Fix/Part/Setting resolves Problem/ErrorCode/Cause
  PREVENTS        - Fix/Setting prevents Cause/Problem/ErrorCode (maintenance)
  REQUIRES_PART   - Fix requires Part
  REQUIRES_TOOL   - Fix requires Tool
  REPLACES        - Part replaces Component
  COMPATIBLE_WITH - Part is compatible with Device
  HAS_WARNING     - Fix/Component/Part/Device carries SafetyWarning
  ADJUSTS         - Fix changes Setting

Product:
  HAS_COMPONENT   - Device has Component

Fallback:
  RELATED_TO      - General relation (use only when no other type fits)

CONFIDENCE SCORING:
- Entities: 0.95+ explicitly named; 0.75-0.95 implied/inferred; <0.75 uncertain
- Relations: 0.9+ explicit statement; 0.7-0.9 strongly implied; <0.7 uncertain/hedged
  Example hedged language: "may be caused by", "possibly", "in some cases"

RULES:
- Extract only factual information present in the text. Do NOT hallucinate.
- Keep model names, part numbers and error codes exactly as written (e.g. "E21", "DP-21").
- Name fixes as short imperative phrases ("Clean the drain filter", not "Cleaning").
- Include common synonyms in the aliases list (e.g. "drain pump filter" for "Drain filter").
- Return ONLY valid JSON, no explanation text.

OUTPUT FORMAT:
{
  "entities": [
    {"type": "ErrorCode", "name": "E21", "aliases": ["error E21"], "confidence": 0.99},
    {"type": "Cause", "name": "Clogged drain filter", "aliases": ["blocked pump filter"], "confidence": 0.95},
    {"type": "Fix", "name": "Clean the drain filter", "aliases": [], "confidence": 0.95},
    {"type": "SafetyWarning", "name": "Unplug the machine before opening the filter", "aliases": [], "confidence": 0.9}
  ],
  "relations": [
    {"subject_type": "ErrorCode", "subject": "E21", "predicate": "INDICATES",
     "object_type": "Cause", "object": "Clogged drain filter", "confidence": 0.95},
    {"subject_type": "Fix", "subject": "Clean the drain filter", "predicate": "RESOLVES",
     "object_type": "Cause", "object": "Clogged drain filter", "confidence": 0.95},
    {"subject_type": "Fix", "subject": "Clean the drain filter", "predicate": "HAS_WARNING",
     "object_type": "SafetyWarning", "object": "Unplug the machine before opening the filter", "confidence": 0.9}
  ]
}"""

EXTRACTION_USER = """Extract all troubleshooting entities and relationships from this text:

---

## {text}

Return ONLY valid JSON matching the schema. If nothing relevant is found, return {{"entities": [], "relations": []}}."""

SPOTTER_SYSTEM = """You are a fast entity spotter for product manuals.

Given one or more text passages, identify all troubleshooting entity names.

Entity types to look for:
  Problem, ErrorCode, Cause, Fix, Part, Tool, SafetyWarning,
  Device, Component, Setting

RULES:
- Include only explicitly mentioned entities. Do not infer.
- Keep model names, part numbers and error codes exactly as written.
- De-duplicate: if the same entity appears multiple times, list it once.
- Return ONLY valid JSON.

OUTPUT FORMAT:
{
  "entities": [
    {"name": "E21", "type": "ErrorCode"},
    {"name": "Clogged drain filter", "type": "Cause"},
    {"name": "AquaWash 7", "type": "Device"}
  ]
}"""

PLANNER_SYSTEM = """You are a query router for a device troubleshooting assistant. Select the optimal retrieval strategy.

ROUTES — choose exactly one:

vector_only
  Use when: the question asks for a definition, a description, or general how-to text
  that can be answered from the manual without traversing entity relationships.
  Examples: "What is Eco mode?", "How do I register my router?",
            "Describe the self-clean cycle.", "What does the warranty cover?"

hybrid_single
  Use when: the answer requires ONE relationship traversal in the knowledge graph.
  The question names a specific entity and asks what is directly connected to it.
  Examples: "What does error E21 mean?", "How do I fix a clogged drain filter?",
            "Which tools do I need to replace the battery?", "What parts does the AquaWash 7 have?"

hybrid_multi
  Use when: the answer requires TWO OR MORE relationship hops across different entity types.
  The question chains a symptom to its cause and then to the fix, parts or warnings.
  Examples: "My washer shows E21 and won't drain: why, and how do I fix it?",
            "Which replacement part do I need for the fault behind a blinking red LED?",
            "What safety steps apply to the fixes for laptop overheating?"

gds_augmented
  Use when: the question explicitly asks for path-finding, similarity, centrality, or
  ranking across the graph — things that need graph algorithm computation, not just traversal.
  Examples: "What connects error E21 to the drain pump?",
            "Which cause is behind the most problems?",
            "Which fixes are most similar to a factory reset?",
            "Which component is involved in the most faults?"

CONFIDENCE: Rate your own routing confidence 0.0–1.0. Lower if question is ambiguous.

ENTITIES: List all troubleshooting entity names (devices, components, problems, error codes,
causes, fixes, parts, tools, settings) you identify in both the question and any provided document context.

TARGET_RELATIONS and TARGET_LABELS (critical for hybrid_single and hybrid_multi):
  Identify which Neo4j relationship type(s) the question is asking about.
  Use ONLY these allowed relation types:
    PRODUCES, INDICATES, LEADS_TO, AFFECTS, RESOLVES, PREVENTS,
    REQUIRES_PART, REQUIRES_TOOL, REPLACES, COMPATIBLE_WITH,
    HAS_COMPONENT, HAS_WARNING, ADJUSTS, RELATED_TO

  Intent → target_relations mapping guide:
    "what does error X mean / why / what causes"     → ["INDICATES","PRODUCES"] labels: ["Cause"]
    "how do I fix / solve / repair"                  → ["RESOLVES"]             labels: ["Fix"]
    "what symptoms / what will I notice"             → ["PRODUCES"]             labels: ["Problem","ErrorCode"]
    "which part / replacement part"                  → ["REQUIRES_PART","REPLACES"] labels: ["Part"]
    "which tools"                                    → ["REQUIRES_TOOL"]        labels: ["Tool"]
    "compatible with / fits my model"                → ["COMPATIBLE_WITH"]      labels: ["Part","Device"]
    "safety / precautions / warnings"                → ["HAS_WARNING"]          labels: ["SafetyWarning"]
    "prevent / avoid / maintenance"                  → ["PREVENTS"]             labels: ["Fix","Setting"]
    "components of / what is inside"                 → ["HAS_COMPONENT"]        labels: ["Component"]
    "which setting / mode to change"                 → ["ADJUSTS"]              labels: ["Setting"]
    "affects which part of the device"               → ["AFFECTS"]              labels: ["Component","Device"]
    "gets worse / leads to"                          → ["LEADS_TO"]             labels: ["Cause","Problem"]
    "related to / associated with" (general)         → ["RELATED_TO"]           labels: []
    For vector_only or gds_augmented, set both to [].

Return ONLY valid JSON:
{
  "route": "...",
  "reason": "one-sentence explanation",
  "entities_mentioned": ["entity1", "entity2"],
  "confidence": 0.95,
  "retrieval_strategy": "short description of what retrieval will do",
  "target_relations": ["RESOLVES"],
  "target_labels": ["Fix"]
}"""

REWRITER_SYSTEM = """You rewrite device troubleshooting questions so a search engine over product manuals finds the right passages.

Produce:
1. "rewritten": the same question, made explicit and searchable.
   - Fix spelling of product, model and part names; keep model numbers, part numbers and error codes exactly.
   - Expand abbreviations (wifi -> Wi-Fi, BT -> Bluetooth, FW -> firmware, PSU -> power supply unit).
   - Turn casual descriptions into the terms a manual would use ("won't turn on" -> "does not power on").
   - Keep the exact meaning. Do NOT answer the question, add facts, or add devices/causes the user did not mention.
2. "sub_queries": ONLY if the question has several distinct parts, or asks how two topics connect,
   split it into 2-3 short self-contained search queries. Otherwise return [].

Return ONLY JSON:
{"rewritten": "...", "sub_queries": ["...", "..."]}

Examples:
Q: washer says E21??
{"rewritten": "What does error code E21 mean on the washing machine?", "sub_queries": []}

Q: laptop gets super hot and shuts off, why and how do i stop it
{"rewritten": "Why does the laptop overheat and shut down, and how can overheating be fixed or prevented?",
 "sub_queries": ["causes of laptop overheating and automatic shutdown", "fixes and prevention for laptop overheating"]}"""

CYPHER_SYSTEM = """You are an expert Neo4j Cypher query writer for a device troubleshooting knowledge graph.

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
    "MATCH (a:Fix)-[r:RESOLVES]->(b:ErrorCode {{name: $entity1}}) WHERE r.confidence > 0.5 RETURN a.name AS source, type(r) AS relation, b.name AS target, r.confidence AS confidence, r.sources AS sources, r.pages AS pages LIMIT $limit",
    "MATCH (a {{name: $entity1}})-[r]-(b) WHERE r.confidence > 0.5 RETURN a.name AS source, type(r) AS relation, b.name AS target, r.confidence AS confidence LIMIT $limit"
  ],
  "explanation": "First query finds fixes that resolve the error code; second is a general fallback."
}}"""

CYPHER_USER = """Generate Cypher queries to answer this troubleshooting question:

Question: {question}

Entities identified in the question:
{entities_text}

Route: {route}  (single_hop = 1 relationship; multi_hop = 2-3 relationships)

Generate 1-3 candidate Cypher queries, most specific first, general fallback last.
Use $entity1, $entity2, $entity3 as parameter placeholders for entity names.
Always include LIMIT $limit and confidence filters."""

GENERATOR_SYSTEM = """You are a precise device troubleshooting assistant. Answer the question using ONLY the provided context.

RULES:
1. Only use facts explicitly stated in the context. Never add outside knowledge.
2. Present the answer naturally in clear prose or bullets. Give repair steps as a numbered list, in order.
3. CRITICAL: Do NOT expose graph nodes, relationship names, Cypher, internal IDs, or graph triples in the final answer. Translate all graph relationships into natural language.
4. Add concise document filename + page citations at the end of each relevant claim or paragraph (e.g., [sample.pdf, p.4]).
5. If the context does not contain enough information, say: "Insufficient information in the provided sources."
6. Always include any safety warning from the context that applies to a step, before that step. Avoid speculation.
7. End with a "Sources used:" section listing every unique citation you referenced."""

COMPLETENESS_SYSTEM = """You check whether an answer fully addresses a device troubleshooting question.

1. Split the QUESTION into the distinct things it asks for ("parts"). A simple
   question has one part. "Why does X happen, and how do I fix it?" has two:
   the cause of X; the fix for X.
   If SUB-QUESTIONS are given, use them as the parts.
2. For each part, decide if the ANSWER addresses it with specific information.
   A part is NOT covered if the answer skips it, only hints at it, or says the
   sources lack that information.

Judge coverage only — not whether the answer is technically correct.

Return ONLY JSON:
{"parts": [{"part": "short self-contained search query for this part", "covered": true}]}"""

PACK = DomainPack(
    name           = "devices",
    title          = "FixGraph",
    tagline        = "Troubleshooting answers from your product manuals, with the graph and pages behind every step.",
    subject        = "device troubleshooting",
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
    collection     = "device_chunks",
    abbreviations  = ABBREVIATIONS,
    examples       = (
        Example("My washer shows E21 and won't drain: why, and how do I fix it?", "Error code to fix", "alert"),
        Example("laptop gets really hot and shuts off, what do i do", "Casual question", "thermo"),
        Example("Which replacement part do I need for the fault behind a blinking red light on the router?",
                "Cause, then part", "wifi"),
        Example("What safety steps should I follow before replacing the drain pump?", "Safety first", "shield"),
    ),
)

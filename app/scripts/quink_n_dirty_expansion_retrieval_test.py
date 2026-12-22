import math

from tabulate import tabulate  # Import the tabulate library

from app.cle.expander import (
    crosslingual_lexical_expansion,
)
from app.cle.models import (
    ModelManager,
)


def weighted_cosine_similarity(dict_a, dict_b):
    """Calculate the Weighted Cosine Similarity between two dictionaries.

    Args:
        dict_a (dict): Token-weight pairs for the first document.
        dict_b (dict): Token-weight pairs for the second document.

    Returns:
        float: Cosine similarity score.
    """
    # Compute the dot product
    intersection = set(dict_a.keys()).intersection(set(dict_b.keys()))
    dot_product = sum(dict_a[token] * dict_b[token] for token in intersection)

    # Compute the norms
    norm_a = math.sqrt(sum(weight**2 for weight in dict_a.values()))
    norm_b = math.sqrt(sum(weight**2 for weight in dict_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def embed_doc(text, lang_code):
    """Embed a document and return a dictionary of significant tokens with their weights.

    Args:
        text (str): The text content of the document.
        lang_code (str): Language code of the document.

    Returns:
        dict: Token-weight pairs.
    """
    normalized_text = text.lower()
    embs = sparse_embedder.encode(
        normalized_text,
        return_dense=False,
        return_sparse=True,
        use_ner=False,
        lang_codes=lang_code,
    )["token_weights"][0]
    thresholded, _ = sparse_embedder.threshold_embeddings(embs, 0.1)
    return thresholded  # Returns a dict with tokens as keys and weights as values


def get_language_expansions(expansion_dict, lang_code):
    """Retrieve expansions relevant to a specific language.

    Args:
        expansion_dict (dict): The expansion output from the lexical expansion process.
        lang_code (str): The target language code.

    Returns:
        set: A set of expansion terms relevant to the specified language.
    """
    expanded_terms = set()
    for term, translations in expansion_dict.items():
        if lang_code in translations:
            expanded_terms.add(translations[lang_code].lower())
    return expanded_terms


# Initialize the model manager and embedder
model_manager = ModelManager()
sparse_embedder = model_manager.get_sparse_embedder()
tokenizer = model_manager.get_tokenizer()

# Define relevant passages in four languages (longer, paragraph-length)
relevant_passages = {
    "en": (
        "Wikipedia is a free encyclopedia that addresses gender bias and related issues. "
        "It strives to provide neutral and comprehensive information, acknowledging the "
        "various forms of prejudice that can affect content accuracy and representation. "
        "By continuously updating its policies, "
        "Wikipedia aims to minimize bias and promote "
        "fairness across all its articles."
    ),
    "it": (
        "Wikipedia è un'enciclopedia libera che affronta il bias di genere, "
        "il pregiudizio e il sesso. "
        "Si impegna a fornire informazioni neutrali e complete, riconoscendo "
        "le diverse forme di "
        "pregiudizio che possono influenzare l'accuratezza e la rappresentazione "
        "dei contenuti. "
        "Aggiornando continuamente le sue politiche, Wikipedia mira a ridurre "
        "il pregiudizio e "
        "promuovere l'equità in tutti i suoi articoli."
    ),
    "fr": (
        "Wikipédia est une encyclopédie libre qui traite des biais de genre, "
        "du sexe et du préjugé. "
        "Elle s'efforce de fournir des informations neutres et complètes, "
        "en reconnaissant les "
        "différentes formes de préjugé pouvant affecter la précision et la "
        "représentation des "
        "contenus. En mettant continuellement à jour ses politiques, "
        "Wikipédia vise à réduire les "
        "préjugés et à promouvoir l'équité dans tous ses articles."
    ),
    "de": (
        "Wikipedia ist eine freie Enzyklopädie, die sich mit Geschlechtervorurteilen, "
        "Geschlecht und "
        "Vorurteil beschäftigt. Sie bemüht sich, neutrale und umfassende "
        "Informationen bereitzustellen, "
        "indem sie die verschiedenen Formen von Vorurteilen anerkennt, "
        "die die Genauigkeit und "
        "Darstellung von Inhalten beeinflussen können. Durch die kontinuierliche "
        "Aktualisierung ihrer "
        "Richtlinien zielt Wikipedia darauf ab, Vorurteile zu minimieren "
        "und Fairness in allen ihren "
        "Artikeln zu fördern."
    ),
}

# Define irrelevant passages in four languages (longer, paragraph-length)
irrelevant_passages = {
    "en": (
        "This passage is about cooking recipes. Let's learn how to bake a cake! "
        "Baking requires precise measurements and careful timing to achieve the "
        "perfect texture and flavor. "
        "From selecting the right ingredients to mastering various techniques, "
        "baking can be both a science and an art. "
        "Whether you're a beginner or an experienced baker, experimenting with "
        "different recipes can lead to delicious results."
    ),
    "it": (
        "Questo passaggio riguarda ricette di cucina. Impariamo a fare una torta! "
        "La cottura richiede misurazioni precise e tempi accurati per ottenere "
        "la consistenza e il sapore perfetti. "
        "Dalla selezione degli ingredienti giusti alla padronanza di diverse "
        "tecniche, cucinare può essere sia una scienza che un'arte. "
        "Che tu sia un principiante o un cuoco esperto, sperimentare con diverse "
        "ricette può portare a risultati deliziosi."
    ),
    "fr": (
        "Ce passage concerne des recettes de cuisine. Apprenons à faire un gâteau ! "
        "La cuisson nécessite des mesures précises et un timing attentif pour "
        "obtenir la texture et la saveur parfaites. "
        "De la sélection des bons ingrédients à la maîtrise de diverses "
        "techniques, la pâtisserie peut être à la fois une science et un art. "
        "Que vous soyez débutant ou pâtissier expérimenté, expérimenter "
        "différentes recettes peut conduire à des résultats délicieux."
    ),
    "de": (
        "Dieser Abschnitt handelt von Kochrezepten. Lernen wir, einen "
        "Kuchen zu backen! "
        "Das Backen erfordert präzise Messungen und sorgfältiges Timing, "
        "um die perfekte Textur und den Geschmack zu erreichen. "
        "Von der Auswahl der richtigen Zutaten bis hin zur Beherrschung "
        "verschiedener Techniken kann Backen sowohl eine Wissenschaft "
        "als auch eine Kunst sein. "
        "Egal, ob Sie Anfänger oder erfahrener Bäcker sind, das "
        "Experimentieren mit verschiedenen Rezepten kann "
        "zu köstlichen Ergebnissen führen."
    ),
}

query = "Wikipedia gender bias"

# Embed query before expansion
query_emb_before = embed_doc(query, "en")
print("Query embedding before expansion:", query_emb_before)

# Perform the expansion
expansion_output = crosslingual_lexical_expansion(
    source_sentence=query,
    words_of_interest=list(query_emb_before.keys()),
    source_lang="en",
    model_manager=model_manager,
    return_flattened=False,
)

# Organize expansions by language
expansions_by_lang = {}
for term, translations in expansion_output.get(query, {}).items():
    for lang_code, expanded_word in translations.items():
        expanded_word = expanded_word.lower()
        if lang_code not in expansions_by_lang:
            expansions_by_lang[lang_code] = set()
        expansions_by_lang[lang_code].add(expanded_word)

print("\nExpansions by language:", expansions_by_lang)

# Compute similarities before expansion for relevant passages
similarities_before_relevant = {}
for lang, doc in relevant_passages.items():
    doc_emb = embed_doc(doc, lang)
    sim = weighted_cosine_similarity(query_emb_before, doc_emb)
    similarities_before_relevant[lang] = sim

# Compute similarities before expansion for irrelevant passages
similarities_before_irrelevant = {}
for lang, doc in irrelevant_passages.items():
    doc_emb = embed_doc(doc, lang)
    sim = weighted_cosine_similarity(query_emb_before, doc_emb)
    similarities_before_irrelevant[lang] = sim

# Compute similarities after expansion for relevant passages
similarities_after_relevant = {}
for lang, doc in relevant_passages.items():
    # Only add expansions relevant to this language, if any
    lang_expansions = expansions_by_lang.get(lang, set())
    expanded_query = query_emb_before.copy()  # Copy to avoid mutating the original
    for term in lang_expansions:
        if term in expanded_query:
            expanded_query[term] += 1  # If the term exists, increment its weight
        else:
            expanded_query[term] = 1  # Else, add the term with a weight of 1
    doc_emb = embed_doc(doc, lang)
    sim = weighted_cosine_similarity(expanded_query, doc_emb)
    similarities_after_relevant[lang] = sim

# Compute similarities after expansion for irrelevant passages
similarities_after_irrelevant = {}
for lang, doc in irrelevant_passages.items():
    # Only add expansions relevant to this language, if any
    lang_expansions = expansions_by_lang.get(lang, set())
    expanded_query = query_emb_before.copy()
    for term in lang_expansions:
        if term in expanded_query:
            expanded_query[term] += 1
        else:
            expanded_query[term] = 1
    doc_emb = embed_doc(doc, lang)
    sim = weighted_cosine_similarity(expanded_query, doc_emb)
    similarities_after_irrelevant[lang] = sim

# Check improvement for relevant passages
improvements_relevant = {}
for lang in relevant_passages.keys():
    before = similarities_before_relevant[lang]
    after = similarities_after_relevant[lang]
    improvement = after - before
    improvements_relevant[lang] = improvement

# Check improvement for irrelevant passages
improvements_irrelevant = {}
for lang in irrelevant_passages.keys():
    before = similarities_before_irrelevant[lang]
    after = similarities_after_irrelevant[lang]
    improvement = after - before
    improvements_irrelevant[lang] = improvement


# Function to format float numbers to four decimal places
def format_float(x):
    return f"{x:.4f}"


# --------------- Printing Aggregated Tables ---------------

# 1. Query Embedding Before Expansion
query_table = [["Token", "Weight"]]
for token, weight in query_emb_before.items():
    query_table.append([token, format_float(weight)])

print("\n**Query Embedding Before Expansion:**\n")
print(tabulate(query_table, headers="firstrow", tablefmt="grid"))

# 2. Expansions by Language
expansion_table = [["Language", "Expansion Terms"]]
for lang, terms in expansions_by_lang.items():
    expansion_table.append([lang, ", ".join(sorted(terms))])

print("\n**Expansions by Language:**\n")
print(tabulate(expansion_table, headers="firstrow", tablefmt="grid"))

languages = ["en", "it", "fr", "de"]

# 5. Comprehensive Summary Table
# Combine all relevant information into a single summary table
comprehensive_summary = []
for lang in languages:
    # Relevant
    before_rel = format_float(similarities_before_relevant.get(lang, 0.0))
    after_rel = format_float(similarities_after_relevant.get(lang, 0.0))
    improvement_rel = f"+{format_float(improvements_relevant.get(lang, 0.0))}"
    # Irrelevant
    before_irrel = format_float(similarities_before_irrelevant.get(lang, 0.0))
    after_irrel = format_float(similarities_after_irrelevant.get(lang, 0.0))
    improvement_irrel = f"+{format_float(improvements_irrelevant.get(lang, 0.0))}"
    # Append both Relevant and Irrelevant
    comprehensive_summary.append(["Relevant", lang, before_rel, after_rel, improvement_rel])
    comprehensive_summary.append(["Irrelevant", lang, before_irrel, after_irrel, improvement_irrel])

comprehensive_headers = [
    "Category",
    "Language",
    "Before Expansion",
    "After Expansion",
    "Improvement",
]

print("\n**Comprehensive Summary of Results:**\n")
print(tabulate(comprehensive_summary, headers=comprehensive_headers, tablefmt="grid"))

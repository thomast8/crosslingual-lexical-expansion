from typing import Dict, List, Optional

import pandas as pd
import torch
import torch.nn.functional as F
from tabulate import tabulate
from transformers import PreTrainedTokenizer

from app.cle.expander import (
    crosslingual_lexical_expansion,
)
from app.models import ModelManager


def multi_hot_encoding(words: List[str], tokenizer: PreTrainedTokenizer) -> torch.Tensor:
    vocab_size = tokenizer.vocab_size
    multi_hot = torch.zeros(vocab_size, dtype=torch.float32)

    for word in words:
        tokens = tokenizer.tokenize(word)
        if not tokens:
            print(f"Warning: No tokens found for word: '{word}'. Skipping.")
            continue

        token_ids = tokenizer.convert_tokens_to_ids(tokens)
        multi_hot[token_ids] = 1.0  # Set corresponding indices to 1

    return multi_hot


def compute_cosine_similarity_matrix(
    vectors_a: Dict[str, torch.Tensor],
    vectors_b: Optional[Dict[str, torch.Tensor]] = None,
) -> pd.DataFrame:
    if vectors_b is None:
        # Compute similarity within vectors_a
        langs_a = list(vectors_a.keys())
        similarity_matrix = pd.DataFrame(index=langs_a, columns=langs_a, dtype=float)

        for lang1 in langs_a:
            for lang2 in langs_a:
                vec1 = vectors_a[lang1].unsqueeze(0)
                vec2 = vectors_a[lang2].unsqueeze(0)
                similarity = F.cosine_similarity(vec1, vec2).item()
                similarity_matrix.at[lang1, lang2] = similarity

    else:
        # Compute similarity between vectors_a and vectors_b
        langs_a = list(vectors_a.keys())
        langs_b = list(vectors_b.keys())
        similarity_matrix = pd.DataFrame(index=langs_a, columns=langs_b, dtype=float)

        for lang1 in langs_a:
            for lang2 in langs_b:
                vec1 = vectors_a[lang1].unsqueeze(0)
                vec2 = vectors_b[lang2].unsqueeze(0)
                similarity = F.cosine_similarity(vec1, vec2).item()
                similarity_matrix.at[lang1, lang2] = similarity

    return similarity_matrix


model_manager = ModelManager()
sparse_embedder = model_manager.get_sparse_embedder()
tokenizer = model_manager.get_tokenizer()

# Example documents in multiple languages
passages = {
    "en": (
        """Wikipedia is a free content online encyclopedia written and maintained by a
community of volunteers, known as Wikipedians, through open collaboration and
the wiki software MediaWiki. Wikipedia is the largest and most-read reference
work in history, and is consistently ranked among the ten most visited websites;
as of August 2024, it was ranked fourth by Semrush, and seventh by Similarweb.
Founded by Jimmy Wales and Larry Sanger on January 15, 2001, Wikipedia has been
hosted since 2003 by the Wikimedia Foundation, an American nonprofit
organization funded mainly by donations from readers.  Wikipedia has been
praised for its enablement of the democratization of knowledge, extent of
coverage, unique structure, and culture. It has been criticized for exhibiting
systemic bias, particularly gender bias against women and geographical bias
against the Global South (Eurocentrism). While the reliability of Wikipedia was
frequently criticized in the 2000s, it has improved over time, receiving greater
praise from the late 2010s onward while becoming an important fact-checking
site. Wikipedia has been censored by some national governments, ranging from
specific pages to the entire site. Articles on breaking news are often accessed
as sources for frequently updated information about those events."""
    ),
    #         "fr": (
    #             """
    # Wikipedia est une encyclopédie en ligne à contenu libre, rédigée et mise à jour
    # par une communauté de bénévoles, connus sous le nom de Wikipédiens, par le biais
    # d'une collaboration ouverte et du logiciel wiki MediaWiki. Wikipédia est
    # l'ouvrage de référence le plus grand et le plus lu de l'histoire. Wikipédia est
    # l'ouvrage de référence le plus important et le plus lu de l'histoire, et se
    # classe régulièrement parmi les dix sites web les plus visités ; en août 2024,
    # elle était classée quatrième par Semrush et septième par Similarweb. Fondé par
    # Jimmy Wales et Larry Sanger le 15 janvier 2001, Wikipédia est hébergé depuis
    # 2003 par la Wikimedia Foundation, une organisation américaine à but non lucratif
    # financée principalement par les dons des lecteurs.  Wikipédia a été saluée pour
    # sa contribution à la démocratisation du savoir, l'étendue de sa couverture, sa
    # structure unique et sa culture. Elle a été critiquée pour ses préjugés
    # systémiques, en particulier les préjugés sexistes à l'encontre des femmes et les
    # préjugés géographiques à l'encontre du Sud (eurocentrisme)."""
    #         ),
    #         "it": (
    #             """
    # Wikipedia è un'enciclopedia online a contenuto libero scritta e mantenuta da una
    # comunità di volontari, nota come Wikipediani, attraverso una collaborazione
    # aperta e il software wiki MediaWiki. Wikipedia è l'opera di consultazione più
    # grande e più letta della storia e si colloca costantemente tra i dieci siti web
    # più visitati. Wikipedia è l'opera di consultazione più importante e più letta
    # della storia, e si classifica regolarmente tra i dieci siti web più visitati;
    # nell'agosto 2024, era al quarto posto secondo Semrush e al settimo secondo
    # Similarweb. Fondato da Jimmy Wales e Larry Sanger il 15 gennaio 2001, Wikipedia
    # è ospitata dal 2003 dalla Wikimedia Foundation, un'organizzazione americana
    # senza scopo di lucro finanziata principalmente dalle donazioni dei lettori.
    # Wikipedia è stata elogiata per la sua capacità di democratizzare la conoscenza,
    # l'ampiezza della copertura, struttura e cultura uniche. È stata criticata per la
    # presenza di pregiudizi sistemici, in particolare pregiudizi di genere contro le
    # donne e pregiudizi geografici contro il Sud globale (eurocentrismo)."""
    #         ),
    "de": (
        """
Wikipedia ist eine Online-Enzyklopädie mit freiem Inhalt, die von einer
Gemeinschaft von Freiwilligen geschrieben und gepflegt wird, bekannt als
Wikipedianer, durch offene Zusammenarbeit und die Wiki-Software MediaWiki.
Wikipedia ist das größte und meistgelesene Nachschlagewerk in der Geschichte und
gehört regelmäßig zu den zehn meistbesuchten Websites. Im August 2024 lag sie
bei Semrush auf Platz vier und bei Similarweb auf Platz sieben. Gegründet von
Jimmy Wales und Larry Sanger am 15. Januar 2001 gegründet, wird Wikipedia seit
2003 von der Wikimedia Foundation, einer amerikanischen Non-Profit-Organisation,
die sich hauptsächlich durch Spenden von Lesern finanziert.  Wikipedia wird für
die Demokratisierung des Wissens, den Umfang der Berichterstattung und die
Kultur gelobt, einzigartige Struktur und Kultur. Sie wurde kritisiert, weil sie
systematische Voreingenommenheit aufweist, insbesondere Voreingenommenheit
gegenüber Frauen und geografische Voreingenommenheit gegenüber dem globalen
Süden (Eurozentrismus)."""
    ),
}

queries = {
    "en": (
        """
Wikipedia gender bias
"""
    ),
    "fr": (
        """
Wikipédia préjugés sexistes
"""
    ),
    "it": (
        """
Wikipedia pregiudizi di genere
"""
    ),
    "de": (
        """
Wikipedia Geschlechtervorurteile
"""
    ),
}

sparse_embeddings_passages = {}
sparse_embeddings_passages_expanded = {}
for lang_code, passage in passages.items():
    embs = sparse_embedder.encode(
        passage,
        return_dense=False,
        return_sparse=True,
        use_ner=False,
        lang_codes=lang_code,
    )["token_weights"][0]
    print(f"Embedded {lang_code}")

    embs_sorted = {k: v for k, v in sorted(embs.items(), key=lambda x: x[1], reverse=True)}

    thresholded_sparse_embs, sparsity = sparse_embedder.threshold_embeddings(embs, 0.1)

    sparse_embeddings_passages[lang_code] = list(thresholded_sparse_embs.keys())

    expanded_words = crosslingual_lexical_expansion(
        source_sentence=passage,
        words_of_interest=list(thresholded_sparse_embs.keys()),
        source_lang=lang_code,
        model_manager=model_manager,
    )
    print(f"Expanded {lang_code}")

    sparse_embeddings_passages_expanded[lang_code] = expanded_words + sparse_embeddings_passages[lang_code]

original_vectors = {lang: multi_hot_encoding(words, tokenizer) for lang, words in sparse_embeddings_passages.items()}
expanded_vectors = {
    lang: multi_hot_encoding(words, tokenizer) for lang, words in sparse_embeddings_passages_expanded.items()
}

# Compute Similarity Matrices
print("\nCalculating cosine similarities between original vectors...\n")
original_similarity = compute_cosine_similarity_matrix(original_vectors)

print("\nCalculating cosine similarities between expanded vectors...\n")
expanded_similarity = compute_cosine_similarity_matrix(expanded_vectors)

print("\nCalculating cosine similarities between original and expanded vectors...\n")
# Compute cross similarities between original and expanded vectors
cross_similarity_matrix = compute_cosine_similarity_matrix(original_vectors, expanded_vectors)

# Format the Similarity Matrices by Rounding
original_similarity_rounded = original_similarity.round(4)
expanded_similarity_rounded = expanded_similarity.round(4)
cross_similarity_matrix_rounded = cross_similarity_matrix.round(4)

# Define the float format for Tabulate
float_format = ".4f"

# Display the Tables with Formatted Floats
print("\nCosine Similarity Between Original Vectors:")
print(
    tabulate(
        original_similarity_rounded,
        headers="keys",
        tablefmt="pretty",
        floatfmt=float_format,
    )
)

print("\nCosine Similarity Between Expanded Vectors:")
print(
    tabulate(
        expanded_similarity_rounded,
        headers="keys",
        tablefmt="pretty",
        floatfmt=float_format,
    )
)

print("\nCosine Similarity Between Original and Expanded Vectors:")
print(
    tabulate(
        cross_similarity_matrix_rounded,
        headers="keys",
        tablefmt="pretty",
        floatfmt=float_format,
    )
)

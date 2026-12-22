# Cross-lingual lexical expansion

Find context-sensitive search terms in English, French, German and Italian. The pipeline ranks WordNet senses using GTE and ConceptNet Numberbatch embeddings, then expands the selected sense across languages.

[Try the browser demo](https://query-expansion-production.up.railway.app/) · [Sense ranking](app/cle_v2/similarity.py) · [Expansion](app/cle_v2/lexical_expansion.py) · [Evaluation](app/evaluate_cle)

Try “bank loan” and “river bank”. The demo illustrates disambiguation with six ambiguous words and a small vocabulary. It runs entirely in the browser using cosine similarity on binary word vectors. The full Python pipeline below uses pretrained models and multilingual lexical resources.

## Research code

This snapshot contains the original and revised pipelines, embedding utilities, optimisation and evaluation scripts, exploratory notebooks and tests. It excludes model weights, private inputs, logs and credentials. Use Python 3.11 in an isolated environment. Initial setup requires network access to fetch model resources. The optional evaluation scripts use an external model through LiteLLM and can incur charges. The optional HTTP language helper reads LANGUAGE_API_URL. The main workflow uses local fastText detection.


## Running the full pipeline
1. Install the requirements by running `pip install -r requirements.txt`
2. Download the FastText language detection model from https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin
3. Download the Numberbatch vectors from https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-19.08.txt.gz
4. Adjust and run `app/create_hdf5/filter_numberbatch_languages.py` to filter the Numberbatch vectors for the languages of interest
5. Adjust and run `app/create_hdf5/numberbatch_to_HDF5.py` to convert the Numberbatch vectors to a HDF5 file
6. Create `res/models` and move lid.176.bin and numberbatch.h5 to the `res/models` folder
7. Run an example cross-lingual lexical expansion `python -m app.cle_v2.main`

## Pipeline description
1. Clean the input sentence from stop words and punctuation
2. Get the sentence and token-level embeddings using GTE
3. Get the word-level embeddings (vectors) of each word in the sentence by averaging the token-level embeddings ( “to”: V1, “ken”: V2 → “token”: avg(V1,V2) )
4. Get the word-level Numberbatch embeddings by searching in the Numberbatch map
5. Get the sentence-level Numberbatch embeddings by getting the Numberbatch embedding of each word and taking their mean as the sentence-level embedding
6. Get the synsets afferent to the word of interest in the sentence
7. Filter out irrelevant synsets by doing part of speech (POS) tagging and only keeping synsets with the same POS tag
8. For each synset construct a sense text by combining definition, examples, lemmas, and hypernyms
9. Embed the sense texts using GTE like in step 2.
10. Embed the sense texts using Numberbatch like in step 5.
11. Select the best synset for the word in the context of the sentence by a weighted (weights were optimised based on a word sense disambiguation) dataset cosine similarity between:
12. GTE sentence and sense text embeddings
13. GTE word and sense text embeddings
14. Numberbatch sentence and sense text embeddings
15. Numberbatch word and sense text embeddings
16. Start from the best synset, retrieve the corresponding synsets in the other languages and get all their lemmas
17. Especially ODENET is missing ILIs with the other WordNets so we also fall back to Numberbatch to get some more synonyms and translations.  This is just a quick fallback and can definitely be improved, maybe by reranking or by other means.
18. We average the Numberbatch vectors for all the lemmas of each language
19. For each language we find the k closest words in the Numberbatch dictionary to the aggregated vector
20. Return the best synset, lemmas from step 12., and lemmas from step 13.
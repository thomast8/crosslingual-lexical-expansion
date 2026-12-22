from testing_wip.numberbatch_sentence_embedding import (
    filter_synsets_by_pos,
    get_synsets,
    lexicons_mapping,
    pos_taggers,
)

homonyms = [
    {
        "word": "match",
        "phrases": [
            "They watched the soccer match with great excitement.",
            "She used a match to light the candle.",
        ],
    },
    {
        "word": "seal",
        "phrases": [
            "The seal clapped its fins together on the ice.",
            "Please seal the envelope before sending the letter.",
        ],
    },
    {
        "word": "mean",
        "phrases": [
            "Don't be mean to your little brother.",
            "What do you mean by that statement?",
        ],
    },
    {
        "word": "pitch",
        "phrases": [
            "He threw the ball with an impressive pitch.",
            "The sales team prepared their pitch for the new product.",
        ],
    },
    {
        "word": "row",
        "phrases": [
            "They decided to row the boat across the lake.",
            "After the argument, there was a long row between them.",
        ],
    },
    {
        "word": "tear",
        "phrases": [
            "A tear rolled down her cheek during the sad movie.",
            "Be careful not to tear your shirt on the nail.",
        ],
    },
    {
        "word": "fair",
        "phrases": [
            "They went to the county fair to enjoy the rides.",
            "She received a fair amount of praise for her work.",
        ],
    },
    {
        "word": "present",
        "phrases": [
            "He gave her a beautiful present for her birthday.",
            "She is present at the meeting every Monday.",
        ],
    },
    {
        "word": "left",
        "phrases": [
            "He turned left at the traffic light.",
            "All of his left shoes were missing.",
        ],
    },
    {
        "word": "kind",
        "phrases": [
            "She is very kind to everyone she meets.",
            "What kind of music do you like?",
        ],
    },
    {
        "word": "lie",
        "phrases": [
            "He decided to lie down after a long day.",
            "She told a lie to avoid getting into trouble.",
        ],
    },
    {
        "word": "scale",
        "phrases": [
            "The musician played a beautiful scale on the piano.",
            "They need to climb the scale to reach the attic.",
        ],
    },
    {
        "word": "set",
        "phrases": [
            "He likes to set the table before dinner.",
            "The sun began to set, painting the sky orange.",
        ],
    },
    {
        "word": "bank",
        "phrases": [
            "She will visit the bank to open a new account.",
            "The pilot had to bank the airplane to the left.",
        ],
    },
    {
        "word": "fair",
        "phrases": [
            "It's only fair that everyone gets a turn.",
            "They enjoyed the fair weather during their picnic.",
        ],
    },
    {
        "word": "bow",
        "phrases": [
            "She took a bow after her performance.",
            "He used a bow to shoot the arrow.",
        ],
    },
    {
        "word": "can",
        "phrases": [
            "She opened a can of soda.",
            "You can achieve anything if you try hard enough.",
        ],
    },
    {
        "word": "duck",
        "phrases": [
            "The duck swam gracefully in the pond.",
            "Quick, duck to avoid the flying ball!",
        ],
    },
    {
        "word": "fine",
        "phrases": [
            "The weather is fine today.",
            "He had to pay a fine for parking illegally.",
        ],
    },
    {
        "word": "jam",
        "phrases": [
            "She spread strawberry jam on her toast.",
            "There was a traffic jam on the highway this morning.",
        ],
    },
]

for homonym in homonyms:
    word = homonym["word"]
    for sentence in homonym["phrases"]:
        synsets = get_synsets(word, lang="en", lexicons=lexicons_mapping)
        filtered_synsets = filter_synsets_by_pos(synsets, word, sentence, language="en", pos_taggers=pos_taggers)
        print(f"Word: {word}")
        print(f"Sentence: {sentence}")
        for synset in filtered_synsets:
            print(f"Synset: {synset} ({synset.definition()})")

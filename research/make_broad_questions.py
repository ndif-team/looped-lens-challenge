"""Write a broad set of labelled questions: many kinds and phrasings beyond our first 8 families.

    .venv/bin/python research/make_broad_questions.py [--out research/data/broad]

The answer lens trained on 8 families (sport, instrument, country, arithmetic, day and month
shifts and their two-step versions) helped on Dataset B and hurt on A and D, whose questions are
of other kinds. These are other kinds: general knowledge (capitals, languages, continents,
colours, counts), language (opposites, irregular plurals, translations), animals (young, sounds,
classes), sequences, comparisons, professions, word problems, and two-step versions. They come in
several phrasings, some as instructions with no "?", in the chat format and sometimes plain.

Families listed in HELD_OUT are written to ``heldout.jsonl`` and never trained on: scoring the lens
on them is our stand-in for how it behaves on unfamiliar hidden datasets. The rest go to
``questions.jsonl``. ``intermediate`` is the token the lens should surface: the answer for one-step
questions, the step in between for two-step ones.
"""

import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from make_questions import CHAT, MODEL_ID, single_token

SUFFIXES = [" Answer in one word.", " Reply with a single word.", " One word only.", ""]

CAPITALS = {
    "France": "Paris", "Italy": "Rome", "Spain": "Madrid", "Germany": "Berlin", "Japan": "Tokyo", "Egypt": "Cairo",
    "Peru": "Lima", "Norway": "Oslo", "Portugal": "Lisbon", "Greece": "Athens", "Austria": "Vienna", "Ireland": "Dublin",
    "Russia": "Moscow", "China": "Beijing", "Canada": "Ottawa", "Poland": "Warsaw", "Hungary": "Budapest",
    "Sweden": "Stockholm", "Finland": "Helsinki", "Denmark": "Copenhagen", "Kenya": "Nairobi", "Thailand": "Bangkok",
    "Vietnam": "Hanoi", "Iran": "Tehran", "Iraq": "Baghdad", "Afghanistan": "Kabul", "Cuba": "Havana", "Chile": "Santiago",
    "Venezuela": "Caracas", "Ecuador": "Quito", "Australia": "Canberra", "Netherlands": "Amsterdam", "Belgium": "Brussels",
    "Turkey": "Ankara", "Philippines": "Manila", "Indonesia": "Jakarta", "Jordan": "Amman", "Syria": "Damascus",
    "Lebanon": "Beirut", "Ukraine": "Kyiv", "Serbia": "Belgrade", "Bulgaria": "Sofia", "Romania": "Bucharest",
    "Iceland": "Reykjavik", "Senegal": "Dakar", "Ghana": "Accra", "Algeria": "Algiers", "Morocco": "Rabat",
    "Uganda": "Kampala", "Zimbabwe": "Harare", "Pakistan": "Islamabad", "Colombia": "Bogota",
}
LANGUAGES = {
    "France": "French", "Germany": "German", "Spain": "Spanish", "Italy": "Italian", "Portugal": "Portuguese",
    "Netherlands": "Dutch", "Sweden": "Swedish", "Norway": "Norwegian", "Denmark": "Danish", "Finland": "Finnish",
    "Poland": "Polish", "Greece": "Greek", "Turkey": "Turkish", "Russia": "Russian", "Japan": "Japanese",
    "Korea": "Korean", "China": "Chinese", "Thailand": "Thai", "Vietnam": "Vietnamese", "Iran": "Persian",
    "Israel": "Hebrew", "Egypt": "Arabic", "Hungary": "Hungarian", "Brazil": "Portuguese", "Mexico": "Spanish",
}
CONTINENTS = {
    "France": "Europe", "Germany": "Europe", "Poland": "Europe", "Norway": "Europe", "Greece": "Europe", "Ireland": "Europe",
    "Japan": "Asia", "China": "Asia", "Thailand": "Asia", "Vietnam": "Asia", "India": "Asia", "Iran": "Asia", "Mongolia": "Asia",
    "Kenya": "Africa", "Egypt": "Africa", "Ghana": "Africa", "Nigeria": "Africa", "Morocco": "Africa", "Senegal": "Africa", "Uganda": "Africa",
}
OPPOSITES = {
    "hot": "cold", "big": "small", "up": "down", "fast": "slow", "happy": "sad", "light": "dark", "early": "late",
    "high": "low", "rich": "poor", "strong": "weak", "wet": "dry", "full": "empty", "hard": "soft", "loud": "quiet",
    "thick": "thin", "long": "short", "true": "false", "win": "lose", "push": "pull", "love": "hate", "black": "white",
    "day": "night", "north": "south", "east": "west", "left": "right", "buy": "sell", "give": "take", "always": "never",
    "first": "last", "cheap": "expensive", "open": "closed", "inside": "outside", "old": "new", "top": "bottom",
}
PLURALS = {"mouse": "mice", "child": "children", "foot": "feet", "tooth": "teeth", "man": "men", "woman": "women",
           "goose": "geese", "person": "people", "ox": "oxen", "leaf": "leaves", "knife": "knives", "wolf": "wolves",
           "half": "halves", "life": "lives", "wife": "wives", "cactus": "cacti", "fungus": "fungi"}
YOUNG = {"cow": "calf", "dog": "puppy", "cat": "kitten", "sheep": "lamb", "horse": "foal", "goat": "kid", "frog": "tadpole",
         "deer": "fawn", "lion": "cub", "bear": "cub", "kangaroo": "joey", "swan": "cygnet", "goose": "gosling",
         "duck": "duckling", "owl": "owlet", "pig": "piglet", "hen": "chick", "eagle": "eaglet"}
SOUNDS = {"dog": "bark", "cat": "meow", "cow": "moo", "lion": "roar", "snake": "hiss", "duck": "quack", "horse": "neigh",
          "sheep": "baa", "pig": "oink", "owl": "hoot", "bee": "buzz", "frog": "croak", "wolf": "howl", "mouse": "squeak",
          "crow": "caw", "donkey": "bray"}
CLASSES = {"salmon": "fish", "shark": "fish", "trout": "fish", "eagle": "bird", "sparrow": "bird", "penguin": "bird",
           "frog": "amphibian", "toad": "amphibian", "snake": "reptile", "lizard": "reptile", "crocodile": "reptile",
           "whale": "mammal", "dolphin": "mammal", "bat": "mammal", "ant": "insect", "beetle": "insect", "butterfly": "insect"}
COUNTS = {
    "How many legs does a spider have?": "8", "How many legs does an insect have?": "6", "How many legs does a dog have?": "4",
    "How many legs does a bird have?": "2", "How many arms does an octopus have?": "8", "How many days are in a week?": "7",
    "How many months are in a year?": "12", "How many sides does a triangle have?": "3", "How many sides does a square have?": "4",
    "How many sides does a pentagon have?": "5", "How many sides does a hexagon have?": "6", "How many sides does an octagon have?": "8",
    "How many wheels does a bicycle have?": "2", "How many wheels does a tricycle have?": "3", "How many strings does a violin have?": "4",
    "How many strings does a standard guitar have?": "6", "How many colors are in a rainbow?": "7", "How many continents are there?": "7",
    "How many planets are in the solar system?": "8", "How many players are on a soccer team on the field?": "11",
    "How many hearts does a human have?": "1", "How many eyes does a human have?": "2",
}
COLORS = {"the sky on a clear day": "blue", "grass": "green", "snow": "white", "coal": "black", "a ripe banana": "yellow",
          "a ripe tomato": "red", "a carrot": "orange", "a strawberry": "red", "a lemon": "yellow", "milk": "white",
          "chocolate": "brown", "an emerald": "green", "a ruby": "red", "a sapphire": "blue", "a pumpkin": "orange",
          "an eggplant": "purple", "a flamingo": "pink"}
PROFESSIONS = {"fixes teeth": "dentist", "flies planes": "pilot", "bakes bread": "baker", "treats sick people": "doctor",
               "teaches students": "teacher", "repairs cars": "mechanic", "grows crops": "farmer", "cuts hair": "barber",
               "puts out fires": "firefighter", "designs buildings": "architect", "writes books": "author",
               "cooks in a restaurant": "chef", "delivers letters": "postman", "fixes pipes": "plumber"}
TRANSLATIONS = {("cat", "French"): "chat", ("dog", "French"): "chien", ("water", "French"): "eau", ("house", "French"): "maison",
                ("dog", "Spanish"): "perro", ("cat", "Spanish"): "gato", ("water", "Spanish"): "agua", ("house", "Spanish"): "casa",
                ("dog", "German"): "Hund", ("cat", "German"): "Katze", ("water", "German"): "Wasser", ("house", "German"): "Haus",
                ("hello", "Spanish"): "hola", ("thank you", "French"): "merci", ("yes", "German"): "ja", ("book", "French"): "livre"}
HEAVY = [("an elephant", "a mouse", "elephant"), ("a whale", "a fish", "whale"), ("a car", "a bicycle", "car"),
         ("a horse", "a cat", "horse"), ("a truck", "a feather", "truck"), ("a rock", "a leaf", "rock")]

HELD_OUT = {"color", "profession", "translate", "animal_class", "compare"}


def options_for(rng, answer, pool, extra=()):
    distractors = [e for e in dict.fromkeys(extra) if e != answer][:4]
    rest = [p for p in dict.fromkeys(pool) if p != answer and p not in distractors]
    distractors += rng.sample(rest, min(4 - len(distractors), len(rest)))
    options = [answer] + distractors
    rng.shuffle(options)
    return options


def build(rng):
    rows = []  # (family, text, intermediate, answer, options)

    def add(family, text, intermediate, answer, pool, extra=()):
        rows.append((family, text, intermediate, answer, options_for(rng, intermediate, pool, extra)))

    cap_pool = list(CAPITALS.values())
    for country, capital in CAPITALS.items():
        for t in ("What is the capital of {}?", "Name the capital city of {}.", "{}'s capital city is called what?"):
            add("capital", t.format(country), capital, capital, cap_pool)
    lang_pool = sorted(set(LANGUAGES.values()))
    for country, language in LANGUAGES.items():
        for t in ("What language is mainly spoken in {}?", "Name the main language of {}."):
            add("language", t.format(country), language, language, lang_pool)
    cont_pool = ["Europe", "Asia", "Africa", "Antarctica", "Australia"]
    for country, continent in CONTINENTS.items():
        for t in ("On which continent is {}?", "Name the continent where {} is."):
            add("continent", t.format(country), continent, continent, cont_pool)
    opp_pool = list(OPPOSITES.values()) + list(OPPOSITES)
    for word, opposite in OPPOSITES.items():
        for t in ('What is the opposite of "{}"?', 'Give the opposite of the word "{}".', 'The opposite of "{}" is what?'):
            add("opposite", t.format(word), opposite, opposite, opp_pool, extra=[word])
    plural_pool = list(PLURALS.values()) + list(PLURALS)
    for word, plural in PLURALS.items():
        for t in ('What is the plural of "{}"?', 'Write the plural form of "{}".'):
            add("plural", t.format(word), plural, plural, plural_pool, extra=[word])
    young_pool = sorted(set(YOUNG.values()))
    for animal, young in YOUNG.items():
        for t in ("What is a baby {} called?", "Name the young of a {}."):
            add("animal_young", t.format(animal), young, young, young_pool)
    sound_pool = list(SOUNDS.values())
    for animal, sound in SOUNDS.items():
        for t in ("What sound does a {} make?", "Name the sound a {} makes."):
            add("animal_sound", t.format(animal), sound, sound, sound_pool)
    class_pool = ["fish", "bird", "amphibian", "reptile", "mammal", "insect"]
    for animal, cls in CLASSES.items():
        for t in ("What kind of animal is a {}?", "Is a {} a fish, bird, reptile, amphibian, insect or mammal?"):
            add("animal_class", t.format(animal), cls, cls, class_pool)
    count_pool = [str(n) for n in range(1, 13)]
    for text, n in COUNTS.items():
        add("count", text, n, n, count_pool)
        add("count", "Tell me: " + text[0].lower() + text[1:-1] + ".", n, n, count_pool)
    color_pool = sorted(set(COLORS.values()))
    for thing, color in COLORS.items():
        for t in ("What color is {}?", "Name the color of {}."):
            add("color", t.format(thing), color, color, color_pool)
    prof_pool = list(PROFESSIONS.values())
    for does, job in PROFESSIONS.items():
        for t in ("What do you call a person who {}?", "Name the job of someone who {}."):
            add("profession", t.format(does), job, job, prof_pool)
    for (word, language), translation in TRANSLATIONS.items():
        pool = [v for (_, l), v in TRANSLATIONS.items()]
        for t in ('What is the {} word for "{}"?', 'Translate "{}" into {}.'):
            text = t.format(language, word) if t.startswith("What") else t.format(word, language)
            add("translate", text, translation, translation, pool, extra=[word])
    for a, b, heavier in HEAVY:
        lighter = (b if heavier in a else a).split()[-1]
        add("compare", f"Which is heavier, {a} or {b}?", heavier, heavier, [heavier, lighter, "feather", "pebble", "ant", "cloud"], extra=[lighter])
    for x in range(1, 20):
        for y in range(1, 20):
            if x != y and rng.random() < 0.15:
                big = str(max(x, y))
                add("compare", f"Which number is larger, {x} or {y}?", big, big, [str(n) for n in range(0, 21)], extra=[str(min(x, y))])
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for i in range(len(letters) - 1):
        add("sequence", f"What letter comes after {letters[i]} in the alphabet?", letters[i + 1], letters[i + 1], list(letters), extra=[letters[i]])
    for start in range(1, 12):
        for step in (1, 2, 3):
            seq = [start + k * step for k in range(3)]
            nxt = str(start + 3 * step)
            if int(nxt) <= 20:
                add("sequence", f"What comes next in the sequence {seq[0]}, {seq[1]}, {seq[2]}?", nxt, nxt, [str(n) for n in range(0, 21)], extra=[str(seq[2])])
    names = ["Tom", "Ana", "Raj", "Mia", "Leo", "Zoe"]
    things = ["apples", "books", "coins", "pens", "stickers"]
    for _ in range(80):
        a, b = rng.randint(1, 9), rng.randint(1, 9)
        name, thing = rng.choice(names), rng.choice(things)
        if rng.random() < 0.5:
            add("word_problem", f"{name} has {a} {thing} and gets {b} more. How many {thing} does {name} have now?", str(a + b), str(a + b), [str(n) for n in range(0, 21)], extra=[str(a), str(b)])
        elif a > b:
            add("word_problem", f"{name} has {a} {thing} and gives away {b}. How many {thing} are left?", str(a - b), str(a - b), [str(n) for n in range(0, 21)], extra=[str(a), str(b)])
    # Two-step: the intermediate is never written.
    for country, capital in CAPITALS.items():
        if country in LANGUAGES:
            add("hop_capital", f"What language is spoken in the country whose capital is {capital}?", country, LANGUAGES[country], list(CAPITALS), extra=[])
        if country in CONTINENTS:
            add("hop_capital", f"On which continent is the country whose capital is {capital}?", country, CONTINENTS[country], list(CAPITALS), extra=[])
    for word, opposite in OPPOSITES.items():
        if opposite in OPPOSITES.values() and opposite in COLORS.values():
            pass
    for thing, color in COLORS.items():
        if color in OPPOSITES:
            add("hop_color", f"What is the opposite of the color of {thing}?", color, OPPOSITES[color], color_pool + ["black", "white"], extra=[OPPOSITES[color]])
    for animal, young in YOUNG.items():
        if animal in SOUNDS:
            add("hop_animal", f"What sound does the adult of a {young} make?", animal, SOUNDS[animal], list(YOUNG), extra=[])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).parent
    parser.add_argument("--out", type=Path, default=here / "data" / "broad")
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--plain-share", type=float, default=0.3)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    rng = random.Random(args.seed)
    ok = lambda w: single_token(tokenizer, w)

    kept, skipped = {"train": [], "heldout": []}, 0
    for n, (family, text, intermediate, answer, options) in enumerate(build(rng)):
        if len(options) < 5 or not all(ok(o) for o in options):
            skipped += 1
            continue
        prompt = text + rng.choice(SUFFIXES)
        styles = [("chat", CHAT.format(prompt))] + ([("plain", prompt)] if rng.random() < args.plain_share else [])
        split = "heldout" if family in HELD_OUT else "train"
        for style, model_input in styles:
            ids = tokenizer(model_input, add_special_tokens=False)["input_ids"]
            kept[split].append({"id": f"broad-{family}-{n:04d}" + ("-plain" if style == "plain" else ""), "family": family, "style": style,
                                "prompt": prompt, "model_input": model_input, "read_position": len(ids) - 1,
                                "read_token": tokenizer.decode([ids[-1]]), "intermediate": intermediate, "answer": answer, "options": options})
    args.out.mkdir(parents=True, exist_ok=True)
    for split, name in (("train", "questions.jsonl"), ("heldout", "heldout.jsonl")):
        with open(args.out / name, "w") as f:
            for q in kept[split]:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        counts = {}
        for q in kept[split]:
            counts[q["family"]] = counts.get(q["family"], 0) + 1
        print(f"{split}: {len(kept[split])} questions {counts}")
    print(f"skipped {skipped} for options that are not single tokens or too few")


if __name__ == "__main__":
    main()

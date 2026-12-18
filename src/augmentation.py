"""Code-switching augmentation (experiment 03) and the simpler strip-Latin baseline fix.

Word lists are generic, hand-written everyday/travel vocabulary. Before training, every
word that appears in the code-switched TEST sentences is removed from them
(`filter_test_words`), so the model never sees a Latin word from the test set.
"""
import random
import re

FR_WORDS = """bonjour bonsoir salut merci pardon oui non peut-être d'accord voilà alors donc mais parce que quand comment pourquoi où combien
avec sans pour chez dans sur sous entre avant après pendant depuis vers jusqu'à aussi encore déjà toujours jamais souvent parfois
très trop assez beaucoup peu plus moins bien mal vite lentement ici là-bas maintenant demain hier aujourd'hui ce soir ce matin
je tu il elle nous ils elles mon ma mes ton ta tes son sa ses notre votre leur ce cette ces quel quelle tout tous toute
voiture taxi bus métro avion aéroport gare billet valise bagage passeport visa douane réservation vol retard horaire quai sortie entrée
hôtel clé réception ascenseur escalier étage lit douche serviette climatisation chauffage petit-déjeuner dîner déjeuner repas
restaurant café thé eau jus lait pain fromage poulet poisson viande légumes salade soupe dessert gâteau sucre sel addition pourboire
marché magasin boutique pharmacie banque poste hôpital médecin police musée plage parc mosquée église centre-ville quartier
prix cher pas cher gratuit carte espèces monnaie euro dirham reçu facture remise promo soldes taille couleur pointure
téléphone portable chargeur batterie internet wifi réseau mot de passe message appel numéro adresse plan direction gauche droite tout droit
problème question réponse rendez-vous travail bureau réunion projet dossier ordinateur imprimante semaine mois année weekend vacances
famille ami amie frère sœur mère père enfant bébé voisin collègue patron client service rapide normal sérieux génial super
chaud froid fatigué malade content désolé prêt libre occupé ouvert fermé plein vide propre sale grand petit nouveau vieux
vraiment exactement franchement normalement surtout environ bref enfin bon ok ça va c'est pas grave tranquille""".split()

EN_WORDS = """hello hi thanks thank sorry yes no maybe okay sure well so but because when how why where what which who whose
with without for from into onto about before after during since until also again always never often sometimes usually
very really quite enough much many more less fast slow here there now tomorrow yesterday today tonight morning evening
i you he she we they me him her us them our their this that these those some any every each all both
car cab bus subway train plane airport terminal gate boarding pass luggage bag suitcase passport visa customs booking flight delay schedule platform exit entrance
key reception elevator stairs floor bed shower towel air conditioning heating breakfast dinner lunch meal
restaurant coffee tea water juice milk bread cheese chicken fish meat vegetables salad soup dessert cake sugar salt bill tip
market shop store mall pharmacy bank post office hospital doctor police museum beach park mosque church downtown neighborhood
price expensive cheap free card cash coins euro receipt invoice discount sale color shoes
phone mobile charger battery internet wifi network password text call number address map directions left right straight
problem question answer appointment work office meeting project file laptop printer week month year weekend holiday
family friend brother sister mother father kid baby neighbor colleague boss customer service quick normal serious great awesome
hot cold tired sick happy busy ready open closed full empty clean dirty big little old nice cool fine
actually exactly honestly basically anyway literally seriously totally ok alright no problem""".split()

AUG_PROB = 0.5          # share of training sentences code-switched in each epoch
AUG_SHARE = (0.2, 0.5)  # share of words replaced in such a sentence
LATIN_TOKEN = re.compile(r"\S*[A-Za-z\u00C0-\u00FF\u0152\u0153]\S*")


def latin_words(text):
    return {w.lower().strip("'") for w in re.findall(r"[A-Za-z\u00C0-\u00FF\u0152\u0153'\-]+", text) if w.strip("'-")}


def filter_test_words(test_texts):
    """Return the FR and EN lists without any word that occurs in the test sentences."""
    test_latin = set().union(*map(latin_words, test_texts))
    fr = [w for w in dict.fromkeys(FR_WORDS) if not (latin_words(w) & test_latin)]
    en = [w for w in dict.fromkeys(EN_WORDS) if not (latin_words(w) & test_latin)]
    assert not (set().union(*map(latin_words, fr + en)) & test_latin), "leakage check failed"
    return fr, en


def codeswitch(text, rng, fr, en, share=AUG_SHARE):
    """Replace 20-50% of the words with French or English words (one language per sentence)."""
    words = text.split()
    if not words:
        return text
    bank = fr if rng.random() < 0.5 else en
    k = max(1, round(rng.uniform(*share) * len(words)))
    for i in rng.sample(range(len(words)), min(k, len(words))):
        words[i] = rng.choice(bank)
    return " ".join(words)


def augment(texts, rng, fr, en, prob=AUG_PROB):
    """Applied afresh at every epoch, to sentences of ALL six varieties equally,
    so the model cannot learn the shortcut 'Latin letters = Darija'."""
    return [codeswitch(t, rng, fr, en) if rng.random() < prob else t for t in texts]


def strip_latin(text):
    """Test-time alternative fix: delete every Latin-script token before classifying."""
    s = re.sub(r"\s+", " ", LATIN_TOKEN.sub(" ", text)).strip()
    return s if s else text


if __name__ == "__main__":
    fr, en = FR_WORDS, EN_WORDS
    print(codeswitch("واش كاين شي طاكسي قريب من هنا", random.Random(0), fr, en))

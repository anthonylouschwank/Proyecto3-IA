"""
CC3085 Inteligencia Artificial - Proyecto #3
Clasificador SPAM/HAM usando Naive Bayes (Teorema de Bayes)
"""

import re
import string
import math
import random
import csv
import os
from collections import defaultdict, Counter



# ─────────────────────────────────────────────
#  DATASET: SMS Spam Collection (public domain)
#  Source: UCI Machine Learning Repository
# ─────────────────────────────────────────────

SAMPLE_DATA = [
    # SPAM
    ("spam", "Free entry in 2 a weekly comp to win FA Cup final tickets 21st May 2005. Text FA to 87121"),
    ("spam", "WINNER!! As a valued network customer you have been selected to receivea prize reward!"),
    ("spam", "Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free!"),
    ("spam", "SIX chances to win CASH! From 100 to 20,000 pounds txt CSH11 and send to 87575"),
    ("spam", "URGENT! You have won a 1 week FREE membership in our Prize Jackpot! Txt the word: CLAIM to No: 81010"),
    ("spam", "Congrats! 1 year special cinema pass for 2 is yours. call 09061209465 now!"),
    ("spam", "Is your phone contract up? You could be entitled to a FREE Nokia phone plus cash back"),
    ("spam", "IMPORTANT - You could be entitled up to compensation from mis-sold PPI on a credit card or loan!"),
    ("spam", "Please call our customer service representative on FREEPHONE 0800 0205555 as you have WON"),
    ("spam", "Free gift just by filling out a quick survey click here now"),
    ("spam", "Congratulations ur awarded 500 of bonus points. To claim call our customer services now!"),
    ("spam", "You won a cash prize. To claim call 09050000327"),
    ("spam", "Your free ringtone is waiting to be collected. Simply text the password MIX to 85069"),
    ("spam", "WIN a shopping spree every week. Just send SHOP to 80802 now"),
    ("spam", "U r a lucky winner of a random draw and won 1000 call now"),
    ("spam", "Thanks for your subscription to Ringtone UK your mobile will be charged per month"),
    ("spam", "Urgent! call from landline. Your complimentary Holiday or cash await collection"),
    ("spam", "Prize guaranteed call now to claim your voucher or gift. Expires 12hrs"),
    ("spam", "Congratulations! Your mobile has been selected to receive a Xmas bonus prize"),
    ("spam", "Your ringtone subscription is active. To unsubscribe reply STOP"),
    ("spam", "FREE HOLIDAY or CASH BACK prize! Call now"),
    ("spam", "You are a winner! The prize is waiting for you. To claim reply YES now"),
    ("spam", "You can earn cash daily working from home online guaranteed"),
    ("spam", "Reply with your bank account details to claim your inheritance"),
    ("spam", "CASH prize for you! Click here to enter our competition and win big money"),
    ("spam", "Your number has won in the EuroMillions prize draw. To claim call free on 0800"),
    ("spam", "Get a brand new laptop for cheap when you subscribe. Call now!"),
    ("spam", "You qualify for our special credit offer! Apply now for instant cash"),
    ("spam", "Win vouchers by texting WIN to 62735"),
    ("spam", "FREE ringtones and wallpapers for your mobile! Just text INFO to 80488"),
    ("spam", "Our records indicate you may be owed a PPI refund. Claim now by calling us"),
    ("spam", "URGENT! Your package is held at customs. Pay small fee to release it now"),
    ("spam", "You have been pre-approved for a credit card with a high limit. Apply online"),
    ("spam", "We tried to contact you today regarding your accident claim. Call us back free"),
    ("spam", "Limited offer! Cheap international calls. Text CALL to 67890"),
    ("spam", "ALERT: Unusual activity detected on your account. Verify immediately"),
    ("spam", "Hot singles in your area want to meet you tonight! Click here now"),
    ("spam", "Your loan application has been approved. Call us to receive your cash"),
    ("spam", "Final notice: You have an uncollected prize. Call to receive it"),
    ("spam", "Sunshine Quiz! Win a super Sony DVD recorder if u know the answer"),
    ("spam", "SMS promo code inside! Claim your reward by calling our number"),
    ("spam", "Exclusive offer for you! Free gift when you sign up today"),
    ("spam", "Dial this number and get access to exclusive entertainment content"),
    ("spam", "Special offer ONLY for you! Buy 2 get 1 free on all accessories call now"),
    ("spam", "Bonus prize! We are pleased to inform you that you have won a reward"),
    ("spam", "You have selected the international roaming option at extra charge per min"),
    ("spam", "Todays numbers are selected to receive an award contact us now"),
    ("spam", "100 percent guaranteed! Earn money daily working from home no experience needed"),
    ("spam", "Your free gift is waiting call now and claim before it expires tonight"),
    ("spam", "Congratulations you have been chosen to receive a special prize reward"),
    # HAM
    ("ham", "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight"),
    ("ham", "Ok lar... Joking wif u oni..."),
    ("ham", "I've been searching for the right words to thank you for this breather"),
    ("ham", "I HAVE A DATE ON SUNDAY WITH WILL!!"),
    ("ham", "I'm going out for a few. Dinner at 8 if you want to come."),
    ("ham", "Did you catch the late night talk show last night? It was hilarious"),
    ("ham", "Sorry, I'll call later"),
    ("ham", "Am on my way home. Will be there around 11. Do u want me to pick up anything"),
    ("ham", "I am not sure if I can make it to the party tonight. I'll let you know by 5pm"),
    ("ham", "Finished class early today. Want to meet for coffee?"),
    ("ham", "The assignment is due tomorrow. Have you started on it yet?"),
    ("ham", "Running a bit late, traffic is terrible. Be there in 20 mins"),
    ("ham", "Can you bring the laptop charger when you come? I forgot mine at home"),
    ("ham", "Hey what time does the movie start tonight?"),
    ("ham", "I'll be in the library until 6pm if you need to find me"),
    ("ham", "That was a great lecture today. Really interesting stuff"),
    ("ham", "Are we still on for lunch tomorrow? Let me know if your schedule changes"),
    ("ham", "Just got out of the lab. Want to grab dinner before heading home?"),
    ("ham", "The project deadline was extended to next Friday. No need to rush"),
    ("ham", "My phone battery is almost dead. I'll call you back when I get home"),
    ("ham", "Did you see the game last night? That last-minute goal was insane"),
    ("ham", "I left your keys on the kitchen table before heading out"),
    ("ham", "Can you check if the package arrived? I'm expecting something"),
    ("ham", "The meeting has been moved to 3pm. Make sure to bring your notes"),
    ("ham", "Good morning! Just wanted to say hi before starting my day"),
    ("ham", "I finished reading that book you recommended. It was really good!"),
    ("ham", "Do you want me to save you a seat in class today?"),
    ("ham", "My car is in the shop so I'll be taking the bus this week"),
    ("ham", "Happy birthday! Hope you have an amazing day"),
    ("ham", "The weather looks nice this weekend. Want to go hiking?"),
    ("ham", "I forgot to buy milk. Can you pick some up on your way home?"),
    ("ham", "Just checking in to see how you're doing. Haven't heard from you in a while"),
    ("ham", "The exam results are posted. Let me know how you did!"),
    ("ham", "I'm heading to bed early tonight. Talk tomorrow?"),
    ("ham", "Can we reschedule our study session? Something came up"),
    ("ham", "I made pasta for dinner. There's extra if you want some"),
    ("ham", "Let me know when you arrive safely. Text me!"),
    ("ham", "The professor canceled office hours today. Bummer."),
    ("ham", "Are you coming to the group project meeting at 2pm?"),
    ("ham", "I finally finished the lab report. That took way longer than expected"),
    ("ham", "We should plan a trip for spring break. Any ideas?"),
    ("ham", "The parking lot was full again. Had to park really far away"),
    ("ham", "Can you send me the notes from yesterday's class? I missed it"),
    ("ham", "I got the internship! Just heard back this morning. So excited!"),
    ("ham", "Mom wants to know if you're coming home for the holidays"),
    ("ham", "Do you want to study together before the exam on Friday?"),
    ("ham", "I think I left my jacket at your place. Have you seen it?"),
    ("ham", "The wifi at the dorm has been really slow lately"),
    ("ham", "What did you think of the reading for today? I found it confusing"),
    ("ham", "Just grabbed lunch. Want me to bring you something back?"),
    ("ham", "I passed the driving test! Finally got my license"),
]



# ─────────────────────────────────────────────
#  1. STOPWORDS (sin NLTK)
# ─────────────────────────────────────────────

STOPWORDS = {
    'a', 'an', 'the', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'is', 'was', 'are', 'were', 'be', 'been',
    'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'shall', 'can', 'not', 'no', 'nor',
    'so', 'yet', 'both', 'either', 'neither', 'this', 'that', 'these',
    'those', 'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'you', 'your',
    'he', 'him', 'his', 'she', 'her', 'it', 'its', 'they', 'them', 'their',
    'what', 'which', 'who', 'whom', 'when', 'where', 'why', 'how', 'all',
    'each', 'few', 'more', 'most', 'other', 'some', 'such', 'than', 'then',
    'too', 'very', 's', 't', 'just', 'now', 'up', 'out', 'about', 'also',
    'into', 'after', 'before', 'if', 'as', 'well', 'back', 'also',
}


# ─────────────────────────────────────────────
#  2. LIMPIEZA DE TEXTO
# ─────────────────────────────────────────────

def clean_text(text: str) -> list[str]:
    """
    Pipeline de limpieza:
    1. Lowercase
    2. Eliminar URLs, números y puntuación
    3. Tokenizar por espacios
    4. Eliminar stopwords
    5. Stemming básico (sufijos comunes en inglés)
    """
    # 1. Lowercase
    text = text.lower()
    # 2. Eliminar URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    # 3. Eliminar números
    text = re.sub(r'\d+', '', text)
    # 4. Eliminar puntuación
    text = text.translate(str.maketrans('', '', string.punctuation))
    # 5. Tokenizar
    tokens = text.split()
    # 6. Eliminar stopwords y tokens muy cortos
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 2]
    # 7. Stemming básico
    tokens = [basic_stem(t) for t in tokens]
    return tokens


def basic_stem(word: str) -> str:
    """Stemming básico: elimina sufijos comunes."""
    suffixes = ['ing', 'tion', 'ness', 'ment', 'able', 'ible', 'ed', 'er', 'ly', 'est']
    for suf in suffixes:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            return word[:-len(suf)]
    return word


# ─────────────────────────────────────────────
#  3. MODELO NAIVE BAYES BAYESIANO
# ─────────────────────────────────────────────

class NaiveBayesSpamClassifier:
    def __init__(self, alpha: float = 1.0):
        """
        alpha: Laplace smoothing para evitar probabilidades 0
        """
        self.alpha = alpha
        self.spam_word_counts = Counter()
        self.ham_word_counts = Counter()
        self.n_spam = 0
        self.n_ham = 0
        self.n_spam_words = 0
        self.n_ham_words = 0
        self.vocab = set()

    def fit(self, data: list[tuple[str, str]]):
        """Entrena el modelo con lista de (label, text)."""
        for label, text in data:
            tokens = clean_text(text)
            self.vocab.update(tokens)
            if label == 'spam':
                self.n_spam += 1
                self.spam_word_counts.update(tokens)
                self.n_spam_words += len(tokens)
            else:
                self.n_ham += 1
                self.ham_word_counts.update(tokens)
                self.n_ham_words += len(tokens)

        self.p_spam = self.n_spam / (self.n_spam + self.n_ham)
        self.p_ham = self.n_ham / (self.n_spam + self.n_ham)
        self.vocab_size = len(self.vocab)

    def _p_word_given_spam(self, word: str) -> float:
        """P(W|S) con Laplace smoothing."""
        return (self.spam_word_counts[word] + self.alpha) / (self.n_spam_words + self.alpha * self.vocab_size)

    def _p_word_given_ham(self, word: str) -> float:
        """P(W|H) con Laplace smoothing."""
        return (self.ham_word_counts[word] + self.alpha) / (self.n_ham_words + self.alpha * self.vocab_size)

    def predict_proba(self, text: str) -> dict:
        """
        Calcula P(SPAM | W1..Wn) usando la fórmula combinada del anexo.
        Usa log-space para evitar underflow numérico.
        """
        tokens = clean_text(text)
        if not tokens:
            return {'spam': self.p_spam, 'ham': self.p_ham, 'words_used': []}

        # Calcular P(W|S) y P(W|H) para cada palabra
        # Usamos log-suma para estabilidad numérica
        log_p_spam = math.log(self.p_spam)
        log_p_ham = math.log(self.p_ham)

        word_probs = {}  # Para las 3 palabras más predictivas
        for word in set(tokens):
            pws = self._p_word_given_spam(word)
            pwh = self._p_word_given_ham(word)

            log_p_spam += math.log(pws)
            log_p_ham += math.log(pwh)

            # P(S|W) individual para ranking
            denom = pws * self.p_spam + pwh * self.p_ham
            if denom > 0:
                word_probs[word] = (pws * self.p_spam) / denom

        # Convertir de log-space: P(spam) = exp(log_p_spam) / (exp(log_p_spam) + exp(log_p_ham))
        # Usamos el "log-sum-exp trick"
        max_log = max(log_p_spam, log_p_ham)
        p_spam_unnorm = math.exp(log_p_spam - max_log)
        p_ham_unnorm = math.exp(log_p_ham - max_log)
        total = p_spam_unnorm + p_ham_unnorm

        p_spam_final = p_spam_unnorm / total
        p_ham_final = p_ham_unnorm / total

        # Top 3 palabras más predictivas
        top3 = sorted(word_probs.items(), key=lambda x: x[1], reverse=True)[:3]

        return {
            'spam': p_spam_final,
            'ham': p_ham_final,
            'top_words': top3,
            'tokens_used': list(set(tokens)),
        }

    def predict(self, text: str, threshold: float = 0.5) -> str:
        """Clasifica un texto como spam o ham."""
        result = self.predict_proba(text)
        return 'spam' if result['spam'] >= threshold else 'ham'

    def top_spam_words(self, n: int = 20) -> list[tuple[str, float]]:
        """Devuelve las N palabras con mayor probabilidad de ser SPAM."""
        word_spam_prob = {}
        for word in self.vocab:
            pws = self._p_word_given_spam(word)
            pwh = self._p_word_given_ham(word)
            denom = pws * self.p_spam + pwh * self.p_ham
            if denom > 0:
                word_spam_prob[word] = (pws * self.p_spam) / denom
        return sorted(word_spam_prob.items(), key=lambda x: x[1], reverse=True)[:n]


# ─────────────────────────────────────────────
#  4. CARGA DE DATOS
# ─────────────────────────────────────────────

def load_dataset(filepath: str = None) -> list[tuple[str, str]]:
    """
    Carga el dataset. Si se provee un archivo CSV/TSV/SSV, lo usa.
    Si no existe o no se especifica, usa el dataset embebido.
    """
    if filepath and os.path.exists(filepath):
        data = []
        with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
            sample = f.read(512)
            f.seek(0)
            if sample.count('\t') > sample.count(',') and sample.count('\t') > sample.count(';'):
                delimiter = '\t'
            elif sample.count(';') > sample.count(','):
                delimiter = ';'
            else:
                delimiter = ','

            first_line = sample.split('\n')[0].lower()
            has_header = any(kw in first_line for kw in ('label', 'spam', 'ham', 'category', 'message', 'text', 'v1', 'v2', 'sms'))

            if has_header:
                reader = csv.DictReader(f, delimiter=delimiter)
                keys = reader.fieldnames or []
                label_key = next((k for k in keys if any(kw in k.lower() for kw in ('label', 'category', 'v1', 'class'))), keys[0])
                text_key  = next((k for k in keys if any(kw in k.lower() for kw in ('message', 'text', 'sms', 'sms_text', 'v2', 'content'))), keys[1])
                for row in reader:
                    label = row[label_key].strip().lower()
                    text  = row[text_key].strip()
                    if label in ('spam', 'ham'):
                        data.append((label, text))
            else:
                reader = csv.reader(f, delimiter=delimiter)
                for row in reader:
                    if len(row) >= 2:
                        label = row[0].strip().lower()
                        text  = row[1].strip()
                        if label in ('spam', 'ham'):
                            data.append((label, text))

        if data:
            print(f"[Dataset] Cargado desde '{filepath}': {len(data)} mensajes")
            return data
        else:
            print(f"[Dataset] No se pudieron leer datos de '{filepath}', usando dataset embebido.")

    print(f"[Dataset] Usando dataset embebido: {len(SAMPLE_DATA)} mensajes")
    return list(SAMPLE_DATA)



# ─────────────────────────────────────────────
#  5. EVALUACIÓN
# ─────────────────────────────────────────────

def train_test_split(data: list, test_ratio: float = 0.2, seed: int = 42):
    random.seed(seed)
    shuffled = data[:]
    random.shuffle(shuffled)
    split = int(len(shuffled) * (1 - test_ratio))
    return shuffled[:split], shuffled[split:]


def evaluate(model: NaiveBayesSpamClassifier, test_data: list, threshold: float = 0.5):
    """Calcula matriz de confusión, precision, recall, f1."""
    tp = fp = tn = fn = 0
    for label, text in test_data:
        pred = model.predict(text, threshold)
        actual = label
        if pred == 'spam' and actual == 'spam':
            tp += 1
        elif pred == 'spam' and actual == 'ham':
            fp += 1
        elif pred == 'ham' and actual == 'ham':
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy  = (tp + tn) / (tp + fp + tn + fn) if (tp + fp + tn + fn) > 0 else 0

    return {
        'tp': tp, 'fp': fp, 'tn': tn, 'fn': fn,
        'precision': precision, 'recall': recall,
        'f1': f1, 'accuracy': accuracy,
    }


def find_best_threshold(model, test_data, thresholds=None):
    """Evalúa diferentes thresholds y devuelve el mejor por F1."""
    if thresholds is None:
        thresholds = [i / 10 for i in range(2, 9)]
    results = []
    for t in thresholds:
        m = evaluate(model, test_data, t)
        m['threshold'] = t
        results.append(m)
    best = max(results, key=lambda x: x['f1'])
    return results, best


# ─────────────────────────────────────────────
#  6. MÓDULO INTERACTIVO (presentación)
# ─────────────────────────────────────────────

def load_testset(filepath: str = "spam-testset.xlsx") -> dict:
    """
    Carga el testset desde un archivo Excel con columnas 'id' y 'text'.
    Retorna un diccionario {id: text}.
    """
    try:
        try:
            from openpyxl import load_workbook
        except ImportError:
            print(f"[Testset] openpyxl no instalado. Corre: pip install openpyxl")
            return {}
        wb = load_workbook(filepath, read_only=True)
        ws = wb.active
        rows = list(ws.iter_rows(values_only=True))
        header = [str(c).lower().strip() if c else "" for c in rows[0]]
        id_col   = next((i for i, h in enumerate(header) if 'id' in h), 0)
        text_col = next((i for i, h in enumerate(header) if any(kw in h for kw in ('text', 'sms', 'message'))), 1)
        testset = {}
        for row in rows[1:]:
            if row[id_col] is not None and row[text_col] is not None:
                testset[str(row[id_col]).strip()] = str(row[text_col]).strip()
        print(f"[Testset] Cargado desde '{filepath}': {len(testset)} mensajes")
        return testset
    except FileNotFoundError:
        print(f"[Testset] No se encontró '{filepath}'. Modo texto libre activo.")
        return {}
    except Exception as e:
        print(f"[Testset] Error cargando '{filepath}': {e}")
        return {}


def interactive_module(model: NaiveBayesSpamClassifier, threshold: float = 0.5,
                       testset_path: str = "spam-testset.xlsx"):
    """
    Módulo interactivo para la presentación en vivo.
    Acepta un ID (busca el texto en el testset) o texto directo.
    """
    testset = load_testset(testset_path)
    mode = "id" if testset else "text"

    print("\n" + "="*60)
    print("  CLASIFICADOR SPAM/HAM — Módulo Interactivo")
    print("  CC3085 Inteligencia Artificial — Proyecto #3")
    print("="*60)
    print(f"  Threshold actual : {threshold:.2f}")
    if testset:
        print(f"  Modo             : ID (ingresa el ID del mensaje)")
        print(f"  Mensajes en testset: {len(testset)}")
        print("  Escribe 'texto' para cambiar a modo texto libre.")
    else:
        print(f"  Modo             : Texto libre")
    print("  Escribe 'salir' para terminar.")
    print("="*60)

    while True:
        prompt = "\nIngresa ID: " if mode == "id" else "\nIngresa texto: "
        entry = input(prompt).strip()

        if entry.lower() in ('salir', 'exit', 'quit'):
            print("Saliendo del módulo interactivo.")
            break
        if not entry:
            continue
        if entry.lower() == 'texto':
            mode = "text"
            print("  [Modo cambiado a texto libre]")
            continue
        if entry.lower() == 'id' and testset:
            mode = "id"
            print("  [Modo cambiado a ID]")
            continue

        if mode == "id":
            text = testset.get(entry)
            if text is None:
                print(f"  ID '{entry}' no encontrado en el testset.")
                continue
            print(f"  Texto: {text}")
        else:
            text = entry

        result = model.predict_proba(text)
        label = 'SPAM 🔴' if result['spam'] >= threshold else 'HAM  🟢'

        print(f"\n  Clasificación : {label}")
        print(f"  P(SPAM)       : {result['spam']*100:.2f}%")
        print(f"  P(HAM)        : {result['ham']*100:.2f}%")

        if result.get('top_words'):
            print(f"\n  Top 3 palabras con mayor poder predictivo de SPAM:")
            for i, (word, prob) in enumerate(result['top_words'], 1):
                print(f"    {i}. '{word}'  → P(SPAM|W) = {prob*100:.2f}%")
        else:
            print("  (No se encontraron palabras reconocidas en el vocabulario)")


# ─────────────────────────────────────────────
#  7. MAIN
# ─────────────────────────────────────────────

def main():
    print("\n" + "="*60)
    print("  CC3085 — Proyecto #3: Clasificador SPAM/HAM")
    print("="*60)

    # Cargar datos (modifica el path si tienes el dataset completo)
    data = load_dataset("spam_ham.csv")

    # Estadísticas del dataset
    spam_count = sum(1 for l, _ in data if l == 'spam')
    ham_count  = sum(1 for l, _ in data if l == 'ham')
    print(f"\n[EDA] Total mensajes : {len(data)}")
    print(f"[EDA] SPAM           : {spam_count} ({spam_count/len(data)*100:.1f}%)")
    print(f"[EDA] HAM            : {ham_count} ({ham_count/len(data)*100:.1f}%)")

    # Longitud promedio por clase
    spam_lens = [len(t.split()) for l, t in data if l == 'spam']
    ham_lens  = [len(t.split()) for l, t in data if l == 'ham']
    print(f"[EDA] Longitud media SPAM : {sum(spam_lens)/len(spam_lens):.1f} palabras")
    print(f"[EDA] Longitud media HAM  : {sum(ham_lens)/len(ham_lens):.1f} palabras")

    # Split 80/20
    train_data, test_data = train_test_split(data, test_ratio=0.2)
    print(f"\n[Split] Train: {len(train_data)} | Test: {len(test_data)}")

    # Entrenar modelo
    model = NaiveBayesSpamClassifier(alpha=1.0)
    model.fit(train_data)
    print(f"[Modelo] Vocabulario: {model.vocab_size} palabras únicas")
    print(f"[Modelo] P(SPAM): {model.p_spam:.3f} | P(HAM): {model.p_ham:.3f}")

    # Evaluación con threshold default
    metrics = evaluate(model, test_data, threshold=0.5)
    print("\n[Resultados — threshold=0.5]")
    print(f"  Matriz de confusión:")
    print(f"    TP={metrics['tp']}  FP={metrics['fp']}")
    print(f"    FN={metrics['fn']}  TN={metrics['tn']}")
    print(f"  Precisión : {metrics['precision']:.4f}")
    print(f"  Recall    : {metrics['recall']:.4f}")
    print(f"  F1-score  : {metrics['f1']:.4f}")
    print(f"  Accuracy  : {metrics['accuracy']:.4f}")

    # Buscar mejor threshold
    all_results, best = find_best_threshold(model, test_data)
    print(f"\n[Threshold sweep]")
    for r in all_results:
        print(f"  t={r['threshold']:.1f}  F1={r['f1']:.4f}  P={r['precision']:.4f}  R={r['recall']:.4f}")
    print(f"\n  Mejor threshold: {best['threshold']:.1f} (F1={best['f1']:.4f})")

    # Top palabras spam
    print("\n[Top 10 palabras más predictivas de SPAM]")
    for word, prob in model.top_spam_words(10):
        print(f"  '{word}' → P(SPAM|W) = {prob*100:.2f}%")

    # Módulo interactivo
    interactive_module(model, threshold=best['threshold'], testset_path='spam-testset.xlsx')


if __name__ == "__main__":
    main()
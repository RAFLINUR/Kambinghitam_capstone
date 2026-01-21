positive_words = [
    "bagus", "mantap", "keren", "baik", "suka", "puas",
    "recommended", "cepat", "mudah", "akurat", "hebat"
]

negative_words = [
    "jelek", "buruk", "lambat", "kecewa", "error",
    "susah", "tidak bagus", "gagal", "ribet"
]

def analyze_sentiment(text):
    if not text:
        return "Netral"

    text = text.lower()

    score = 0
    for word in positive_words:
        if word in text:
            score += 1

    for word in negative_words:
        if word in text:
            score -= 1

    if score > 0:
        return "Positif"
    elif score < 0:
        return "Negatif"
    else:
        return "Netral"

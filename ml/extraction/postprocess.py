def build_fields(words, labels):
    result = {}
    current_field = None

    for word, label in zip(words, labels):
        if label.startswith("B-"):
            current_field = label[2:]
            result[current_field] = word

        elif label.startswith("I-") and current_field:
            result[current_field] += " " + word

    return result
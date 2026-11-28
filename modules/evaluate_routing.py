from rag import classify_retrieval

questions = [
    # ---------- single-hop: one fact, one retrieval ----------
    {
        "question": "How many Jersey cows are in the Sunny Hills Farm dairy herd?",
        "expected": "single-hop"
    },
    {
        "question": "In what year was the Coralina Marine Park established?",
        "expected": "single-hop"
    },
    {
        "question": "When did Nova Bikes introduce its first electric bike, the E-Glide?",
        "expected": "single-hop"
    },
    {
        "question": "What time does the daily duck parade start at Sunny Hills Farm?",
        "expected": "single-hop"
    },
    {
        "question": "Which Nova bike is the only one with a steel frame?",
        "expected": "single-hop"
    },

    # ---------- multi-hop: needs facts from separate parts of the PDF ----------
    {
        "question": "At Sunny Hills Farm, which costs more: an adult admission ticket or a whole Brennan Red apple pie?",
        "expected": "multi-hop"
    },
    {
        "question": "Who leads the Animal Care department at Sunny Hills Farm, and how many horses does the farm keep?",
        "expected": "multi-hop"
    },
    {
        "question": "Which field is larger at Sunny Hills Farm, the strawberry field or the pumpkin field, and by how many acres?",
        "expected": "multi-hop"
    },
    {
        "question": "How many years passed between the opening of Coralina's airport and the creation of the Coralina Marine Park?",
        "expected": "multi-hop"
    },
    {
        "question": "What is the price of the Nova Kiddo 16, and which Nova store has an indoor children's track?",
        "expected": "multi-hop"
    }
]

correct = 0

for item in questions:
    predicted = classify_retrieval(item["question"])
    is_correct = predicted == item["expected"]
    correct += is_correct

    print(f'\nQuestion: {item["question"]}')
    print(f'Expected: {item["expected"]}')
    print(f'Predicted: {predicted}')
    print(f'Correct: {is_correct}')

print(f'\nRouting Accuracy: {correct / len(questions):.2%}')
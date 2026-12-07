import re
from transformers import pipeline

def load_pipelines():
    classifier = pipeline("zero-shot-classification", model="valhalla/distilbart-mnli-12-1")
    absa = pipeline("text-classification", model="yangheng/deberta-v3-base-absa-v1.1")
    ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
    return classifier, absa, ner

def split_clauses(text):
    """Tách đoạn văn thành các vế ý độc lập để bắt trọn mọi khía cạnh"""
    # Tách theo dấu chấm, chấm phẩy, từ nối tương phản, hoặc cụm ', and '
    clauses = re.split(
        r'[.!?;]+|\b(?:but|though|although|however|while|yet)\b|,\s+(?:and|so)\b', 
        text, 
        flags=re.IGNORECASE
    )
    # Tách tiếp những vế liệt kê dài qua dấu phẩy nếu vế đó có hơn 4 từ
    final_clauses = []
    for c in clauses:
        sub_parts = [p.strip() for p in c.split(',') if len(p.strip()) > 3]
        final_clauses.extend(sub_parts)
    return final_clauses

def compute_satisfaction_score(label, confidence):
    """Quy đổi nhãn + độ tin cậy sang thang điểm hài lòng thực tế (0 - 100%)"""
    if label == "Positive":
        return int(round(50 + confidence * 50))   # Từ 50% -> 100%
    elif label == "Negative":
        return int(round(50 - confidence * 50))   # Từ 0% -> 50%
    return 50                                     # Neutral = 50%

def analyze_review(text, classifier, absa):
    # 1. Đánh giá tổng quan toàn bộ bài review
    overall_res = absa(text, text_pair="overall experience")[0]
    ov_score = compute_satisfaction_score(overall_res["label"], overall_res["score"])
    overall_sentiment = {
        "label": overall_res["label"],
        "confidence": overall_res["score"],
        "satisfaction": ov_score
    }

    # 2. Tách vế câu trước -> Dò chủ đề trên TỪNG VẾ để không bỏ sót khía cạnh nào
    candidate_topics = [
        "price and value", "staff and service", "room and facilities", 
        "food and dining", "location and view", "atmosphere and cleanliness"
    ]
    clauses = split_clauses(text)
    if not clauses:
        clauses = [text]

    # Lưu vế câu khớp nhất cho từng chủ đề tìm được
    topic_best_clause = {}
    for clause in clauses:
        res = classifier(clause, candidate_labels=candidate_topics, multi_label=True)
        for label, score in zip(res['labels'], res['scores']):
            if score > 0.45:  # Ngưỡng chuẩn khi xét trên từng vế ngắn
                if label not in topic_best_clause or score > topic_best_clause[label][1]:
                    topic_best_clause[label] = (clause, score)

    # 3. Chấm điểm cảm xúc cho từng chủ đề tìm được dựa trên đúng vế câu của nó
    detected_topics = list(topic_best_clause.keys())
    aspect_details = []
    
    for aspect, (evidence_clause, _) in topic_best_clause.items():
        res = absa(evidence_clause, text_pair=aspect)[0]
        sat_score = compute_satisfaction_score(res['label'], res['score'])
        aspect_details.append({
            "aspect": aspect.title(),
            "sentiment": res['label'],
            "confidence": res['score'],
            "satisfaction": sat_score,
            "evidence": evidence_clause
        })
        
    return overall_sentiment, detected_topics, aspect_details

def analyze_request(text, classifier, ner):
    intents = [
        "book accommodation / hotel",
        "find restaurant / dining",
        "flight & transport inquiry",
        "ask directions & itinerary",
        "tour & attraction booking",
        "complaint / customer support"
    ]
    intent_res = classifier(text, candidate_labels=intents)
    top_intents = [
        {"intent": label, "score": score}
        for label, score in zip(intent_res['labels'][:3], intent_res['scores'][:3])
    ]
    
    entities = ner(text)
    extracted = []
    label_map = {
        "LOC": "📍 Địa điểm (Location)",
        "ORG": "🏢 Tổ chức / Thương hiệu (Org)",
        "PER": "👤 Tên người (Person)",
        "MISC": "🏷️ Khác (Misc)"
    }
    # 1. Gộp các token bị cắt (chứa dấu ##) khi hiển thị thực thể NER
    for ent in entities:
        clean_word = ent['word'].replace(" ##", "").replace("##", "")
        extracted.append({
            "Thực thể": clean_word,
            "Phân loại": label_map.get(ent['entity_group'], ent['entity_group']),
            "Độ tin cậy": f"{ent['score']:.0%}"
        })
        
    # 2. Bỏ \b trước \$ để bắt chuẩn các mức giá tiền như $400
    dates_or_numbers = re.findall(
        r'(?:\$\d+(?:,\d{3})*|\b(?:\d+\s*(?:stars?|nights?|days?|people|adults?|guests?)|next\s+\w+|tomorrow|weekend)\b)', 
        text, flags=re.IGNORECASE
    )
    for item in dates_or_numbers:
        extracted.append({
            "Thực thể": item,
            "Phân loại": "📅 Thời gian / Tiêu chí (Context)",
            "Độ tin cậy": "100%"
        })
        
    return top_intents, extracted
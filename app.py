import streamlit as st
from nlp_models import load_pipelines, analyze_review, analyze_request

st.set_page_config(page_title="MyTravelHelper AI", page_icon="✈️", layout="wide")

st.title("✈️ MyTravelHelper — Trợ lý Phân tích Du lịch Thông minh")
st.caption("Hệ thống phân tích cảm xúc đa khía cạnh (ABSA), nhận diện chủ đề & trích xuất thực thể sử dụng Hugging Face Transformers.")

@st.cache_resource
def get_models():
    return load_pipelines()

with st.spinner("Đang khởi động các mô hình AI trên CPU..."):
    classifier, absa, ner = get_models()

tab1, tab2 = st.tabs(["📝 Phân tích Review Du lịch (ABSA & Topic)", "💬 Phân tích Yêu cầu Khách hàng (Intent & NER)"])

# ================= TAB 1: PHÂN TÍCH REVIEW =================
with tab1:
    col_input, col_output = st.columns([1, 1.2], gap="large")
    
    with col_input:
        st.subheader("1. Nhập đánh giá của khách hàng")
        review_text = st.text_area(
            "Nội dung Review (Tiếng Anh):",
            placeholder="Ví dụ: The hotel rooms were super clean and spacious, though the food was a bit expensive...",
            height=160
        )
        analyze_rev_btn = st.button("🔍 Phân tích Review", type="primary", use_container_width=True)

    with col_output:
        st.subheader("2. Kết quả phân tích chi tiết")
        if analyze_rev_btn:
            if review_text.strip():
                with st.spinner("Đang tách vế câu và phân tích từng khía cạnh..."):
                    overall, topics, aspect_details = analyze_review(review_text, classifier, absa)
                
                emoji_map = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}
                ov_label = overall["label"]
                
                m1, m2 = st.columns(2)
                m1.metric(
                    "Đánh giá tổng quan", 
                    f"{emoji_map.get(ov_label, '⚪')} {ov_label}", 
                    f"Điểm hài lòng: {overall['satisfaction']}/100"
                )
                m2.metric("Số khía cạnh phát hiện", f"{len(topics)} khía cạnh")
                
                st.divider()
                st.write("**Phân tích Cảm xúc theo từng Khía cạnh (Aspect-Based Sentiment):**")
                
                if aspect_details:
                    for item in aspect_details:
                        s_label = item["sentiment"]
                        badge = emoji_map.get(s_label, "⚪")
                        with st.container(border=True):
                            c1, c2 = st.columns([2, 1.2])
                            c1.markdown(f"**{item['aspect']}**")
                            c2.markdown(f"**{badge} {s_label}** — Điểm: **{item['satisfaction']}/100**")
                            st.progress(item["satisfaction"] / 100.0)
                            st.caption(f"💬 Dẫn chứng: *\"{item['evidence']}\"* (Độ tin cậy AI: {item['confidence']:.0%})")
                else:
                    st.info("Không phát hiện rõ khía cạnh cụ thể nào trong đánh giá này.")
            else:
                st.warning("Vui lòng nhập nội dung review.")
        else:
            st.info("👈 Nhập nội dung review và nhấn **Phân tích Review** ở cột bên trái để xem kết quả.")

# ================= TAB 2: PHÂN TÍCH YÊU CẦU =================
with tab2:
    col_req_in, col_req_out = st.columns([1, 1.2], gap="large")
    
    with col_req_in:
        st.subheader("1. Nhập yêu cầu của du khách")
        req_text = st.text_area(
            "Câu yêu cầu (Tiếng Anh):",
            placeholder="Ví dụ: I want to book a 5-star hotel near the beach in Greece for 4 nights...",
            height=140
        )
        analyze_req_btn = st.button("🚀 Phân tích Yêu cầu", type="primary", use_container_width=True)

    with col_req_out:
        st.subheader("2. Ý định & Thông tin trích xuất")
        if analyze_req_btn:
            if req_text.strip():
                with st.spinner("Đang nhận diện ý định và thực thể..."):
                    top_intents, entities = analyze_request(req_text, classifier, ner)
                
                best_intent = top_intents[0]
                st.success(f"🎯 **Ý định chính:** {best_intent['intent'].upper()} (Độ tin cậy: {best_intent['score']:.0%})")
                
                with st.expander("Xem phân phối xác suất Top 3 ý định"):
                    for it in top_intents:
                        st.write(f"- {it['intent']}: **{it['score']:.1%}**")
                        st.progress(float(it['score']))
                
                st.divider()
                st.write("**Các thực thể & thông số trích xuất được (NER & Context):**")
                if entities:
                    st.dataframe(entities, use_container_width=True, hide_index=True)
                else:
                    st.info("Không tìm thấy địa danh hoặc thông số cụ thể nào.")
            else:
                st.warning("Vui lòng nhập câu yêu cầu.")
        else:
            st.info("👈 Nhập câu yêu cầu và nhấn **Phân tích Yêu cầu** ở cột bên trái để xem kết quả.")
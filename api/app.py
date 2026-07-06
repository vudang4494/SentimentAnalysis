import streamlit as st
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from core.sentiment_analyzer import VietnameseSentimentAnalyzer

# Cấu hình trang Streamlit
st.set_page_config(
    page_title="Vietnamese Sentiment Analysis",
    page_icon="🤖",
    layout="centered"
)

# Khởi tạo hoặc lấy model từ cache để tránh load lại nhiều lần
@st.cache_resource
def load_analyzer():
    return VietnameseSentimentAnalyzer()

def main():
    st.title("Phân Tích Cảm Xúc Tiếng Việt 🇻🇳")
    st.markdown("Hệ thống đánh giá chất lượng và mức độ hài lòng của khách hàng qua văn bản.")
    
    with st.spinner("Đang tải mô hình AI (có thể mất một chút thời gian lần đầu)..."):
        analyzer = load_analyzer()
        
    st.write("---")
    
    # Khu vực nhập liệu
    st.subheader("Nhập Feedback / Đánh giá của khách hàng:")
    user_input = st.text_area(
        "Nhập nội dung vào đây", 
        height=150, 
        placeholder="Ví dụ: Sản phẩm này tuyệt vời, giao hàng nhanh, rất ưng ý!"
    )
    
    if st.button("Phân tích cảm xúc", type="primary"):
        if user_input.strip() == "":
            st.warning("Vui lòng nhập văn bản cần phân tích!")
        else:
            with st.spinner("Đang phân tích..."):
                label, confidence, scores = analyzer.predict(user_input)
                
                if label:
                    st.write("---")
                    st.subheader("Kết Quả Phân Tích:")
                    
                    # Hiển thị kết quả chính
                    if "Tích cực" in label:
                        st.success(f"**Kết luận:** {label} (Độ tin cậy: {confidence:.1%})")
                        st.balloons()
                    elif "Tiêu cực" in label:
                        st.error(f"**Kết luận:** {label} (Độ tin cậy: {confidence:.1%})")
                    else:
                        st.info(f"**Kết luận:** {label} (Độ tin cậy: {confidence:.1%})")
                        
                    # Hiển thị chi tiết từng nhãn
                    st.write("### Chi tiết điểm số (Confidence Scores):")
                    
                    # Sắp xếp để hiển thị cho đẹp
                    for l, score in scores.items():
                        # Thanh tiến trình thể hiện phần trăm
                        st.write(f"**{l}**: {score:.1%}")
                        st.progress(float(score))
                        
    st.write("---")
    st.caption("Mô hình AI: *wonrax/phobert-base-vietnamese-sentiment* (PhoBERT)")

if __name__ == "__main__":
    main()

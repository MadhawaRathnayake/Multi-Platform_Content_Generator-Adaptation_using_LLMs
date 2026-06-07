import streamlit as st
import requests
import json

# Page config
st.set_page_config(page_title="AI Content Generator", page_icon="📝")

st.title("📝 Multi-Platform Content Generator")
st.markdown("""
Generate a base social media post and automatically adapt it for LinkedIn, X, and Reddit.
""")

# Sidebar for inputs
with st.sidebar:
    st.header("Content Settings")
    topic = st.text_area("What is the topic?", placeholder="e.g., The importance of sustainable energy")
    tone = st.selectbox("Select Tone", ["Professional", "Casual", "Enthusiastic", "Informative", "Witty"])
    audience = st.text_input("Target Audience", placeholder="e.g., Tech professionals, Students")
    
    generate_btn = st.button("Generate Content", type="primary")

# Main content area
if generate_btn:
    if not topic or not audience:
        st.error("Please provide both a topic and a target audience.")
    else:
        with st.spinner("Generating and adapting content..."):
            try:
                # API Call to FastAPI
                response = requests.post(
                    "http://localhost:8000/generate",
                    json={
                        "topic": topic,
                        "tone": tone,
                        "audience": audience
                    }
                )
                
                if response.status_code == 200:
                    data = response.json()
                    
                    st.success("Content Generated Successfully!")
                    
                    # Display Keywords
                    st.subheader("Key Terms Extracted")
                    st.write(", ".join(data["keywords"]))
                    
                    # Tabs for different platforms
                    tab_base, tab_linkedin, tab_x, tab_reddit = st.tabs([
                        "Base Post", "LinkedIn", "X (Twitter)", "Reddit"
                    ])
                    
                    with tab_base:
                        st.info("The original post generated from your inputs.")
                        st.write(data["base_post"])
                        st.button("Copy Base Post", on_click=lambda: st.write("Copied! (Mock)"), key="copy_base")
                        
                    # Find adaptations
                    adaptations = {a["platform"]: a["content"] for a in data["adaptations"]}
                    
                    with tab_linkedin:
                        st.markdown("### LinkedIn Version")
                        st.write(adaptations.get("linkedin", "Not available"))
                        
                    with tab_x:
                        st.markdown("### X (Twitter) Version")
                        st.write(adaptations.get("x", "Not available"))
                        
                    with tab_reddit:
                        st.markdown("### Reddit Version")
                        st.write(adaptations.get("reddit", "Not available"))
                        
                else:
                    st.error(f"Error from API: {response.text}")
                    
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to the backend server. Make sure FastAPI is running on http://localhost:8000")
            except Exception as e:
                st.error(f"An unexpected error occurred: {str(e)}")

else:
    st.info("Enter details in the sidebar and click 'Generate Content' to begin.")

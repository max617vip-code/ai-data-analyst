import streamlit as st
import pandas as pd
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq

# Настройка страницы
st.set_page_config(page_title="AI Data Analyst", layout="wide")
st.title("🤖 AI Аналитик данных (OpenAI + Grok)")

# Загрузка файла
uploaded_file = st.file_uploader("Загрузите ваш CSV файл", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.write("### Предпросмотр данных:", df.head())

    # Выбор модели
    model_choice = st.selectbox("Выберите модель:", ["OpenAI (GPT-4o)", "Grok (Llama-3.3)"])
    api_key = st.text_input("Введите ваш API Key:", type="password")
    
    if api_key:
        try:
            # Инициализация LLM
            if model_choice == "OpenAI (GPT-4o)":
                llm = ChatOpenAI(model="gpt-4o", temperature=0, openai_api_key=api_key)
            else:
                # Актуальная модель для Groq
                llm = ChatGroq(groq_api_key=api_key, model_name="llama-3.3-70b-versatile")
            
            # Создание агента с обработкой ошибок парсинга
            agent = create_pandas_dataframe_agent(
                llm, 
                df, 
                verbose=True, 
                allow_dangerous_code=True,
                handle_parsing_errors=True
            )

            # Запрос пользователя
            query = st.text_input("Что нужно узнать о данных?")
            
            # Фильтр безопасности
            forbidden = ["del", "drop", "exec", "import os", "rm"]
            
            if query:
                if any(word in query.lower() for word in forbidden):
                    st.error("⚠️ Запрос содержит запрещенные команды!")
                else:
                    with st.spinner("Агент анализирует..."):
                        response = agent.invoke(query)
                        st.write("### Ответ агента:")
                        st.write(response['output'])
        except Exception as e:
            st.error(f"Ошибка при работе с API: {e}")
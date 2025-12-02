import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util
import torch

# --- Configuração da Página ---
st.set_page_config(page_title="Comparador de Produtos AI", layout="wide")

# --- Função de Carregamento do Modelo (Com Cache) ---
# O @st.cache_resource impede que o modelo recarregue a cada clique
@st.cache_resource
def carregar_modelo():
    # Modelo leve e eficiente para PT-BR
    return SentenceTransformer('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2')

# --- Título e Instruções ---
st.title("🔍 Comparador de Bases de Dados com AI")
st.markdown("""
Esta ferramenta usa Inteligência Artificial para comparar produtos entre duas planilhas CSV,
mesmo que os nomes não estejam escritos exatamente iguais.
""")

# Carrega o modelo assim que o app abre
with st.spinner('Carregando o cérebro da IA (isso acontece apenas uma vez)...'):
    model = carregar_modelo()

# --- Sidebar: Configurações e Upload ---
with st.sidebar:
    st.header("1. Upload dos Arquivos")
    file_minha_base = st.file_uploader("Sua Base (CSV)", type="csv")
    file_revenda = st.file_uploader("Base Revendedor (CSV)", type="csv")
    
    st.markdown("---")
    st.header("2. Ajuste Fino")
    # Slider para definir o quão rigorosa é a comparação
    threshold = st.slider(
        "Nível de Certeza (Threshold)", 
        min_value=0.0, max_value=1.0, value=0.75, step=0.05,
        help="Quanto maior, mais idêntico o produto precisa ser. Recomendado: 0.75"
    )

# --- Lógica Principal ---
if file_minha_base and file_revenda:
    try:
        # Ler os CSVs
        df_meu = pd.read_csv(file_minha_base)
        df_revenda = pd.read_csv(file_revenda)

        st.info(f"Carregado: **{len(df_meu)}** produtos na sua base e **{len(df_revenda)}** na base do revendedor.")

        # Seleção de Colunas
        col1, col2 = st.columns(2)
        with col1:
            col_nome_meu = st.selectbox("Qual coluna tem o NOME do produto na SUA base?", df_meu.columns)
        with col2:
            col_nome_revenda = st.selectbox("Qual coluna tem o NOME do produto na base REVENDA?", df_revenda.columns)

        # Botão de Processar
        if st.button("Roda a Comparação"):
            
            progress_bar = st.progress(0)
            status_text = st.empty()

            # 1. Gerar Embeddings
            status_text.text("Entendendo os produtos do revendedor...")
            corpus_embeddings = model.encode(df_revenda[col_nome_revenda].astype(str).values, convert_to_tensor=True)
            progress_bar.progress(30)

            status_text.text("Entendendo os seus produtos...")
            query_embeddings = model.encode(df_meu[col_nome_meu].astype(str).values, convert_to_tensor=True)
            progress_bar.progress(60)

            # 2. Busca Semântica
            status_text.text("Cruzando as informações...")
            hits = util.semantic_search(query_embeddings, corpus_embeddings, top_k=1)
            progress_bar.progress(90)

            # 3. Montar Resultados
            resultados = []
            for i, hit in enumerate(hits):
                melhor_match = hit[0]
                score = melhor_match['score']
                idx_revenda = melhor_match['corpus_id']
                
                meu_prod = df_meu.iloc[i][col_nome_meu]
                # Pega a linha inteira do revendedor para contexto
                match_revenda = df_revenda.iloc[idx_revenda][col_nome_revenda]
                
                if score >= threshold:
                    status = "Encontrado"
                else:
                    status = "Não Encontrado"

                resultados.append({
                    'Meu Produto': meu_prod,
                    'Match Encontrado': match_revenda if score >= threshold else None,
                    'Sugestão (Abaixo do corte)': match_revenda if score < threshold else None,
                    'Similaridade (%)': round(score * 100, 2),
                    'Status': status
                })

            df_resultado = pd.DataFrame(resultados)
            progress_bar.progress(100)
            status_text.text("Concluído!")

            # --- Exibição dos Resultados ---
            st.markdown("### Resultados")
            
            tab1, tab2 = st.tabs(["✅ Encontrados", "❌ Não Encontrados"])
            
            df_encontrados = df_resultado[df_resultado['Status'] == "Encontrado"]
            df_nao_encontrados = df_resultado[df_resultado['Status'] == "Não Encontrado"]

            with tab1:
                st.write(f"Total: {len(df_encontrados)}")
                st.dataframe(df_encontrados.style.background_gradient(subset=['Similaridade (%)'], cmap="Greens"))
                
                # Botão Download Encontrados
                csv_encontrados = df_encontrados.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Baixar CSV (Encontrados)",
                    data=csv_encontrados,
                    file_name="produtos_encontrados.csv",
                    mime="text/csv",
                )

            with tab2:
                st.write(f"Total: {len(df_nao_encontrados)}")
                st.write("A coluna 'Sugestão' mostra o que a IA achou mais parecido, mas que foi reprovado pelo seu nível de certeza.")
                st.dataframe(df_nao_encontrados)

                # Botão Download Não Encontrados
                csv_nao = df_nao_encontrados.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="Baixar CSV (Não Encontrados)",
                    data=csv_nao,
                    file_name="produtos_sem_match.csv",
                    mime="text/csv",
                )

    except Exception as e:
        st.error(f"Erro ao processar arquivos: {e}")
        st.write("Dica: Verifique se seus arquivos CSV estão separados por vírgula e codificados em UTF-8.")

else:
    st.info("Por favor, faça o upload dos dois arquivos CSV na barra lateral para começar.")
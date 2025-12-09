#%% BIBLIOTECAS

import matplotlib
matplotlib.use('Qt5Agg')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from tqdm import tqdm
import locale
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from scipy.stats import shapiro, jarque_bera
import statsmodels.api as sm

#%% IMPLICITA

# === 1. Carregar a base ===
file_path = r"C:/Users/alana/OneDrive/Área de Trabalho/TCC II/BaseTPF.xlsx"
df = pd.read_excel(file_path, sheet_name=0)

# === 2. Ajustes iniciais ===
df['DATA'] = pd.to_datetime(df['DATA'])
df['VENCIMENTO'] = pd.to_datetime(df['VENCIMENTO'])

# === 3. Separar os títulos ===
ntnb = df[df['TITULO'] == 'NTN-B'].copy()
ltn = df[df['TITULO'] == 'LTN'].copy()

# === 4. Função para interpolar taxa ===
def interpolar_taxa_unificada(dataframe, target_days, group_col='DATA'):
    resultados = []
    for data, grupo in dataframe.groupby(group_col):
        grupo = grupo.copy()
        grupo['dias'] = (grupo['VENCIMENTO'] - data).dt.days
        grupo = grupo[grupo['dias'] > 0]
        
        grupo_media = grupo.groupby('dias', as_index=False)['TAXA'].mean()
        
        if grupo_media.empty:
            continue
        
        dias_min = grupo_media['dias'].min()
        dias_max = grupo_media['dias'].max()
        
        # Se dá para interpolar normalmente, faça
        if dias_min <= target_days <= dias_max:
            taxa_interp = np.interp(target_days, grupo_media['dias'], grupo_media['TAXA'])
            distancia = 0
        else:
            # Se não dá, usar o VENCIMENTO MAIS PRÓXIMO ACIMA DE target_days
            dias_proximos = grupo_media['dias'][grupo_media['dias'] >= target_days]
            if dias_proximos.empty:
                continue  # se nem isso tiver, pula
            dia_mais_proximo = dias_proximos.min()
            taxa_interp = grupo_media.loc[grupo_media['dias'] == dia_mais_proximo, 'TAXA'].values[0]
            distancia = int(dia_mais_proximo - target_days)
        
        # Grava resultado
        resultados.append({
            'DATA': data,
            'TAXA_INTERPOLADA': taxa_interp,
            'DISTANCIA_DIAS': distancia
        })
    
    return pd.DataFrame(resultados)

# === 5. Interpolar taxas para 360 dias (12 meses) ===
interpolado_ltn = interpolar_taxa_unificada(ltn, target_days=360)
interpolado_ntnb = interpolar_taxa_unificada(ntnb, target_days=360)


# === 6. Calcular BEIR ===
df_implicita = pd.merge(interpolado_ltn, interpolado_ntnb, on='DATA', suffixes=('_nom', '_real'))
df_implicita['BEIR_360d'] = df_implicita['TAXA_INTERPOLADA_nom'] - df_implicita['TAXA_INTERPOLADA_real']

# === 7. Manter apenas o último valor de cada mês ===
df_implicita = df_implicita.sort_values('DATA')
df_implicita['AnoMes'] = df_implicita['DATA'].dt.to_period('M')
df_implicita = df_implicita.groupby('AnoMes').last().reset_index()
df_implicita['DATA'] = df_implicita['AnoMes'].dt.to_timestamp()
df_implicita = df_implicita[['DATA', 'BEIR_360d']].copy()

df_implicita.to_excel(r"C:\Users\alana\OneDrive\Área de Trabalho\TCC II\df_implicita.xlsx", index=False)

#%% ARIMA


try:
    from pmdarima import auto_arima
except ImportError:
    print("Erro: A biblioteca 'pmdarima' não está instalada. Use 'pip install pmdarima'.")
    exit()

# Configura o locale para meses em português
try:
    locale.setlocale(locale.LC_TIME, 'pt_BR.UTF-8')  # Linux/mac
except:
    locale.setlocale(locale.LC_TIME, 'Portuguese_Brazil.1252')  # Windows

# 1. Leitura da base
df = pd.read_excel('BaseIPCAMes.xlsx')
df.columns = ['data', 'ipca']
df.set_index('data', inplace=True)
df.index = pd.to_datetime(df.index)
df = df.asfreq('MS')
serie_ipca = df['ipca']

resultados = []

datas_corte = pd.date_range(start='2015-01-01', end='2024-12-01', freq='MS') 


for data_corte in tqdm(datas_corte):
    # INCLUI o IPCA do mês da projeção
    serie = serie_ipca.loc[:data_corte]
    
    if len(serie.dropna()) < 24:
        continue

    try:
        # OTIMIZAÇÃO DINÂMICA
        modelo = auto_arima(serie,
                            seasonal=False,
                            stepwise=True,
                            suppress_warnings=True,
                            error_action='ignore')
        
      
        p, d, q = modelo.order
        aic = modelo.aic()
        bic = modelo.bic()
        
        previsao = modelo.predict(n_periods=12)
        ipca_acumulado_previsto = np.sum(previsao)

        # Período projetado
        inicio_proj = data_corte + pd.DateOffset(months=1)
        fim_proj = data_corte + pd.DateOffset(months=12)

        # Formatação
        data_realizada = data_corte.strftime('%b/%y')
        periodo_proj = f"{inicio_proj.strftime('%b/%Y')} a {fim_proj.strftime('%b/%Y')}"
        data_projecao = fim_proj 

        # ARMAZENAMENTO DOS RESULTADOS
        resultados.append({
            'Data Realizada a Projeção': data_projecao,
            'Período de Projeção': periodo_proj,
            'Data da Projeção': data_realizada,
            'Projeção': f"{ipca_acumulado_previsto*100:.2f}%",
            
            # --- NOVOS CAMPOS DE DIAGNÓSTICO ---
            'p': p,
            'd': d,
            'q': q,
            'Modelo ARIMA': f'({p},{d},{q})',
            'AIC': aic,
            'BIC': bic
        })
        
    except Exception as e:
        print(f'Erro na otimização em {data_corte.strftime("%Y-%m")}: {e}')

# 3. DataFrame final
df_arima = pd.DataFrame(resultados)

print(df_arima[['Data da Projeção', 'Modelo ARIMA', 'AIC', 'BIC', 'Projeção']].head())
 #%% ANALISE DO MODELO ARIMA
 
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf
from statsmodels.stats.diagnostic import acorr_ljungbox


# FREQUÊNCIA DOS MODELOS ARIMA

# Tabela de frequência dos modelos mais selecionados
freq_modelos = df_arima['Modelo ARIMA'].value_counts().reset_index()
freq_modelos.columns = ['Modelo ARIMA', 'Frequência']

print(freq_modelos)

# Gráfico de barras da frequência dos modelos
plt.figure(figsize=(8, 4))
plt.bar(freq_modelos['Modelo ARIMA'], freq_modelos['Frequência'])
plt.xticks(rotation=45)
plt.title("Frequência dos Modelos ARIMA nas Janelas Rolling")
plt.xlabel("Modelo ARIMA (p,d,q)")
plt.ylabel("Número de vezes selecionado")
plt.tight_layout()
plt.show()

# Converter previsão
df_arima['Projecao_12m'] = (
    df_arima['Projeção']
    .str.replace('%', '', regex=False)
    .str.replace(',', '.', regex=False)
    .astype(float)
)

# IPCA 12m REAL (soma dos últimos 12 IPCA mensais)
ipca_12m_real = serie_ipca.rolling(window=12).sum()
df_ipca_12m = ipca_12m_real.to_frame(name='IPCA_12m_real')
df_ipca_12m.index.name = 'data'

# Preparar df_arima para juntar com o realizado
df_arima_erro = df_arima.copy()
df_arima_erro = df_arima_erro.rename(columns={'Data Realizada a Projeção': 'data'})
df_arima_erro['data'] = pd.to_datetime(df_arima_erro['data'])

# Juntar previsão x observado
df_arima_erro = df_arima_erro.merge(df_ipca_12m, on='data', how='left')

# Erro em p.p.: previsão - realizado (ambos em %)
df_arima_erro['IPCA_12m_real_pct'] = df_arima_erro['IPCA_12m_real'] * 100

df_arima_erro['erro_pp'] = df_arima_erro['Projecao_12m'] - df_arima_erro['IPCA_12m_real_pct']
df_arima_erro['erro_absoluto_pp'] = df_arima_erro['erro_pp'].abs()

print(df_arima_erro[['data', 'Projecao_12m', 'IPCA_12m_real_pct', 'erro_pp']].head())

# Linha IPCA real
df_arima_erro = df_arima_erro[df_arima_erro['data'] <= '2026-01-01']

plt.plot(df_arima_erro['data'], 
         df_arima_erro['IPCA_12m_real_pct'],
         label='IPCA - 12 meses',
         linewidth=2)

# Linha ARIMA projetado
plt.plot(df_arima_erro['data'], 
         df_arima_erro['Projecao_12m'],
         label='Projeção ARIMA - 12 meses',
         linewidth=2)

# Gráfico
plt.title("Figura 2 - Comparação entre Projeções de 12 meses do Modelo ARIMA e IPCA Acumulado 12 meses",
          fontsize=14, fontweight='bold')
plt.xlabel("Data", fontsize=12)
plt.ylabel("Percentual (%)", fontsize=12)
plt.legend(loc='upper left', fontsize=11)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# ERROS ARIMA
y_true = df_arima_erro['IPCA_12m_real_pct']
y_pred = df_arima_erro['Projecao_12m']

# --- MAE ---
mae = np.mean(np.abs(y_true - y_pred))

# --- RMSE ---
rmse = np.sqrt(np.mean((y_true - y_pred)**2))

# --- SMAPE ---
smape = 100 * np.mean(
    np.abs(y_pred - y_true) / ((np.abs(y_true) + np.abs(y_pred)) / 2)
)

print(f"MAE:  {mae:.4f} p.p.")
print(f"RMSE: {rmse:.4f} p.p.")
print(f"SMAPE: {smape:.2f}%")

#%% IPCA ACUMULADO 12 MESES

# === 1. Importar o arquivo de IPCA observado ===
ipca_path = r"C:\Users\alana\OneDrive\Área de Trabalho\TCC II\TCC II - 2025.01\BaseIPCAMes.xlsx"
xls_ipca = pd.ExcelFile(ipca_path)
df_ipca_obs = pd.read_excel(xls_ipca, sheet_name='Planilha1')

# Converter data e calcular o IPCA acumulado em 12 meses
df_ipca_obs['DATA'] = pd.to_datetime(df_ipca_obs['DATA'])
df_ipca_obs['IPCA_12m'] = df_ipca_obs['IPCA MÊS'].rolling(window=12).sum()

# Filtrar o período de jan/2014 a dez/2024
start_date = '2015-01-01'
end_date = '2024-12-01'
df_ipca_12m = df_ipca_obs[(df_ipca_obs['DATA'] >= start_date) & (df_ipca_obs['DATA'] <= end_date)].copy()

# Manter apenas data e IPCA acumulado
df_ipca = df_ipca_12m[['DATA', 'IPCA_12m']].copy()

#%% FOCUS

# Caminho do arquivo
file_path = r"C:\Users\alana\OneDrive\Área de Trabalho\TCC II\BaseFocus.xlsx" 

# Carrega a planilha
xls = pd.ExcelFile(file_path)

# Lê a aba 'IPCA'
df_focus = pd.read_excel(xls)

# Converte a coluna de datas
df_focus['Data'] = pd.to_datetime(df_focus['Data'])

# Converte as colunas de inflação para formato decimal (de % para proporção)
df_focus['Infl. 12 m'] = df_focus['Infl. 12 m'] / 100
df_focus['Infl. 12 m suav.'] = df_focus['Infl. 12 m suav.'] / 100

# Ordena e agrupa para pegar o último valor de cada mês
df_focus = df_focus.sort_values('Data')
df_focus['AnoMes'] = df_focus['Data'].dt.to_period('M')  
df_focus = df_focus.groupby('AnoMes').last().reset_index()
df_focus['Data'] = df_focus['AnoMes'].dt.to_timestamp()  
df_focus = df_focus.drop(columns='AnoMes')  
#%% df_final 

arima = df_arima.copy()
ipca = df_ipca.copy()
focus = df_focus.copy()
imp = df_implicita.copy()

# Padronizar nomes das datas
arima.rename(columns={"Data Realizada a Projeção": "data"}, inplace=True)
ipca.rename(columns={"DATA": "data"}, inplace=True)
focus.rename(columns={"Data": "data"}, inplace=True)
imp.rename(columns={"DATA": "data"}, inplace=True)

#Converter para datetime
arima["data"] = pd.to_datetime(arima["data"], errors="coerce")
ipca["data"] = pd.to_datetime(ipca["data"], errors="coerce")
focus["data"] = pd.to_datetime(focus["data"], errors="coerce")
imp["data"] = pd.to_datetime(imp["data"], errors="coerce")

# Renomear colunas
arima.rename(columns={"Projeção": "arima_12m"}, inplace=True)
focus.rename(columns={"Infl. 12 m": "focus_12m"}, inplace=True)
imp.rename(columns={"BEIR_360d": "implicita_12m"}, inplace=True)
ipca.rename(columns={"IPCA_12m": "ipca_12m"}, inplace=True)

#config dados de projecao arima
arima["arima_12m"] = (
    arima["arima_12m"]
    .astype(str)                         
    .str.extract(r"([\d\.,]+)")[0]       
    .str.replace(",", ".", regex=False)
)

arima["arima_12m"] = pd.to_numeric(arima["arima_12m"], errors="coerce")

#Construir df_final
df_final = ipca.merge(
    arima[["data", "arima_12m"]],
    on="data",
    how="left"
)

df_final = df_final.merge(
    focus[["data", "focus_12m"]],
    on="data",
    how="left"
)

df_final = df_final.merge(
    imp[["data", "implicita_12m"]],
    on="data",
    how="left"
)

# Manter apenas datas com IPCA
df_final = df_final.dropna(subset=["ipca_12m"])

#Deixar no formato final
df_final = df_final.sort_values("data").reset_index(drop=True)

cols_mult = ["ipca_12m", "focus_12m", "implicita_12m"]

for col in cols_mult:
    df_final[col] = df_final[col] * 100

print(df_final.head())
print(df_final.columns)
print(df_final.shape)

#%% ANALISE DE ERROS IMPLICITA 

# IPCA real (12 meses)
y_true = df_final['IPCA_12m']

# Inflação implícita (12 meses)
y_pred = df_final['implicita_12m']

# MAE
mae_impl = np.mean(np.abs(y_true - y_pred))

# RMSE
rmse_impl = np.sqrt(np.mean((y_true - y_pred)**2))

# SMAPE
smape_impl = 100 * np.mean(
    np.abs(y_pred - y_true) / ((np.abs(y_true) + np.abs(y_pred)) / 2)
)

print(f"MAE Implícita:  {mae_impl:.4f} p.p.")
print(f"RMSE Implícita: {rmse_impl:.4f} p.p.")
print(f"SMAPE Implícita: {smape_impl:.2f}%")

# ---------------------------------
# 2) Tabela de métricas da Inflação Implícita
# ---------------------------------

tabela_impl = pd.DataFrame({
    'Métrica': ['MAE (p.p.)', 'RMSE (p.p.)', 'SMAPE (%)'],
    'Valor': [round(mae_impl, 3), round(rmse_impl, 3), round(smape_impl, 2)]
})

print("\n=== Métricas de Erro - Inflação Implícita (IPCA 12m) ===")
print(tabela_impl)

# ---------------------------------
# 3) Gráfico IPCA x Inflação Implícita
# ---------------------------------

df_impl_plot = df_final.dropna(subset=['IPCA_12m', 'implicita_12m']).copy()

plt.figure(figsize=(12, 5))

plt.plot(df_impl_plot.index,
         df_impl_plot['IPCA_12m'],
         label='IPCA - 12 meses',
         linewidth=2)

plt.plot(df_impl_plot.index,
         df_impl_plot['implicita_12m'],
         label='Inflação Implícita - 12 meses',
         linewidth=2)

plt.title("Figura 4 - Comparação entre o IPCA acumulado 12 meses e a Inflação Implícita de 12 meses",
          fontsize=14, fontweight='bold')

plt.xlabel("Data")
plt.ylabel("Percentual (%)")
plt.legend(loc='upper left', fontsize=11)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

#%% ANALISE DE ERROS FOCUS

# IPCA real (12 meses)
y_true = df_final['IPCA_12m']

# Previsão Focus (12 meses)
y_pred = df_final['focus_12m']

# MAE
mae_focus = np.mean(np.abs(y_true - y_pred))

# RMSE
rmse_focus = np.sqrt(np.mean((y_true - y_pred)**2))

# SMAPE
smape_focus = 100 * np.mean(
    np.abs(y_pred - y_true) / ((np.abs(y_true) + np.abs(y_pred)) / 2)
)

print(f"MAE Focus:  {mae_focus:.4f} p.p.")
print(f"RMSE Focus: {rmse_focus:.4f} p.p.")
print(f"SMAPE Focus: {smape_focus:.2f}%")

# ---------------------------------
# 2) Tabela de métricas do Focus
# ---------------------------------

tabela_focus = pd.DataFrame({
    'Métrica': ['MAE (p.p.)', 'RMSE (p.p.)', 'SMAPE (%)'],
    'Valor': [round(mae_focus, 3), round(rmse_focus, 3), round(smape_focus, 2)]
})

print("\n=== Métricas de Erro - Previsões Focus (IPCA 12m) ===")
print(tabela_focus)

# ---------------------------------
# 3) Gráfico IPCA x Focus
# ---------------------------------

df_focus_plot = df_final.dropna(subset=['IPCA_12m', 'focus_12m']).copy()

plt.figure(figsize=(12, 5))

plt.plot(df_focus_plot.index,
         df_focus_plot['IPCA_12m'],
         label='IPCA - 12 meses',
         linewidth=2)

plt.plot(df_focus_plot.index,
         df_focus_plot['focus_12m'],
         label='Previsão Focus - 12 meses',
         linewidth=2)

plt.title("Figura 3 - Comparação entre o IPCA acumulado 12 meses e a Previsão do Focus de 12 meses",
          fontsize=14, fontweight='bold')

plt.xlabel("Data")
plt.ylabel("Percentual (%)")
plt.legend(loc='upper left', fontsize=11)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


#%% RESULTADOS FINAIS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm


#MÉTRICAS DE ERRO (MAE, RMSE, SMAPE) POR MODELO

def calcular_metricas(y_true, y_pred):
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    smape = 100 * np.mean(
        np.abs(y_pred - y_true) / ((np.abs(y_true) + np.abs(y_pred)) / 2)
    )
    return mae, rmse, smape

# Série "verdadeira": IPCA 12m
y_true = df_final['IPCA_12m']

metricas = []

for nome, col in [('ARIMA', 'arima_12m'),
                  ('Focus', 'focus_12m'),
                  ('Inflação Implícita', 'implicita_12m')]:

    y_pred = df_final[col]

    mae, rmse, smape = calcular_metricas(y_true, y_pred)

    metricas.append({
        'Modelo': nome,
        'MAE (p.p.)': round(mae, 3),
        'RMSE (p.p.)': round(rmse, 3),
        'SMAPE (%)': round(smape, 2),
    })

tabela_metricas = pd.DataFrame(metricas)

print("\n=== Métricas de Erro dos Modelos (IPCA 12m) ===")
print(tabela_metricas)

#GRÁFICO: IPCA x PREVISÕES (ARIMA, FOCUS, IMPLÍCITA)

plt.figure(figsize=(12, 6))

plt.plot(df_final.index,
         df_final['IPCA_12m'],
         label='IPCA - 12 meses',
         linewidth=2)

plt.plot(df_final.index,
         df_final['arima_12m'],
         label='ARIMA - 12 meses',
         linewidth=1.8)

plt.plot(df_final.index,
         df_final['focus_12m'],
         label='Focus - 12 meses',
         linewidth=1.8)

plt.plot(df_final.index,
         df_final['implicita_12m'],
         label='Inflação Implícita - 12 meses',
         linewidth=1.8)

plt.title("Figura 5 - Comparação entre o IPCA acumulado em 12 meses e as Previsões dos Modelos",
          fontsize=14, fontweight='bold')

plt.xlabel("Data")
plt.ylabel("Percentual (%)")
plt.legend(loc='upper left', fontsize=10)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

#%%ESTATÍSTICAS DESCRITIVAS DAS SÉRIES

series_desc = {
    "IPCA": df_final["IPCA_12m"],
    "Focus": df_final["focus_12m"],
    "ARIMA": df_final["arima_12m"],
    "Inflação Implícita": df_final["implicita_12m"]
}

estatisticas = []

for nome, serie in series_desc.items():
    estatisticas.append({
        "Série": nome,
        "Mínimo (%)": round(serie.min(), 2),
        "Máximo (%)": round(serie.max(), 2),
        "Média (%)": round(serie.mean(), 2),
        "Desvio-Padrão (%)": round(serie.std(), 2)
    })

tabela_estatisticas = pd.DataFrame(estatisticas)

print("\n=== Estatísticas Descritivas das Séries (IPCA 12m) ===")
print(tabela_estatisticas)

arquivo_excel = "resultados_modelos_inflacao.xlsx"

with pd.ExcelWriter(arquivo_excel, engine="openpyxl") as writer:
    tabela_metricas.to_excel(writer, sheet_name="Metricas_Erro", index=False)
    tabela_reg.to_excel(writer, sheet_name="Regressoes_Eficiencia", index=False)
    tabela_estatisticas.to_excel(writer, sheet_name="Estatisticas_Descritivas", index=False)

print(f"\nArquivo Excel salvo como: {arquivo_excel}")



#%% COMPORTAMENTO SÉRIE DO IPCA

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

df = pd.read_excel("BaseIPCAMes.xlsx")
df.columns = ["data", "ipca"]
df["data"] = pd.to_datetime(df["data"])
df.set_index("data", inplace=True)
df = df.asfreq("MS")  

ipca_12m = df["ipca"].rolling(window=12).sum()

fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(ipca_12m.index, ipca_12m, color="#8B0000", linewidth=2,
        label="IPCA Acumulado 12 Meses (%)")

# Crise cambial / inflação alta 2003–2004 
ax.axvline(pd.Timestamp("2003-01-01"), color="purple", linestyle="--",
           linewidth=1.5, label="Crise 2003–2004")

# Crise de 2008 
ax.axvline(pd.Timestamp("2008-09-01"), color="red", linestyle="--",
           linewidth=1.2, label="Crise de 2008")

# COVID-19 
ax.axvline(pd.Timestamp("2020-03-01"), color="orange", linestyle="--",
           linewidth=1.5, label="COVID-19")

# Gráfico
ax.set_title(r"$\bf{Figura\ 1\ -\ Evolução\ do\ IPCA\ Acumulado\ 12\ Meses\ no\ Brasil\ no\ período\ de\ 2000\ a\ 2024}$",
             fontsize=14, pad=10)

ax.set_xlabel("Ano")
ax.set_ylabel("IPCA Acumulado 12 Meses (%)")

# Eixo x em anos
ax.xaxis.set_major_locator(mdates.YearLocator(2))   
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

plt.xticks(rotation=0)

ax.grid(True, linestyle="--", alpha=0.3)

ax.legend(loc="upper right", frameon=True)

plt.tight_layout()
plt.show()
